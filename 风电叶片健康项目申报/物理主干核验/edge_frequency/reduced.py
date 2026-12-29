"""Structural part of the pitched blade-element model. Air forces set to zero.
The WM torsion equation is implicit in the section axes, acceleration and bending.
"""
import numpy as np
from periodic import Periodic,diff,matrix,floquet,project
from beam import mv,wt,dot,skew,gram,tensor
from spectrum import rz,T,E,Z,TAU,PITCH

class Reduced:
    def __init__(self,b,nt,cone=True,trans=True,couple=True):
        self.b=b
        self.nt=nt
        self.U=b.U[:,:5]
        self.d=diff(nt)
        self.gs=np.array([b.gravity(x) for x in TAU*np.arange(nt)/nt])
        self.couple=couple
        if not trans: self.gs[:,:2]=0
        C=b.damping(np.tile(Z,(len(b.s),1)),b.modelR)
        self.raw=np.stack([np.array([b.M,b.gyro+C,b.base+g[2]*b.kw]) for g in self.gs],axis=1)
        self.linear=project(self.raw,self.U)
        self.y=b.A@self.U
        self.dy=b.D@self.U
        self.drive=np.einsum('j,jai,tja->ti',b.w*b.mu,self.y[:,:3],self.gs[:,None,:]-b.r[:,None]*(b.W@b.W@Z)*(1 if cone else Z))
        self.cone=cone
        self.e=np.eye(5)[1]
        self.J=tensor(b.modelR,b.mass[:,3:])
        self.B=tensor(b.modelR,b.C[:,3:])[:,:2,:2]
        self.compliance=tensor(rz(-T.twist),1/b.C[:,3:])
        self.stretch=b.C[:,3:5].sum(1)/b.C[:,2]
        self.torsion=b.K[5::6,5::6]
        self.ds=np.diff(b.s)[:,None]/2

    def outer(self,f):
        return np.concatenate([np.cumsum(((f[...,1:,:]+f[...,:-1,:])*self.ds)[...,::-1,:],axis=-2)[...,::-1,:],
                               np.zeros_like(f[...,:1,:])],axis=-2)
    def spin(self,q,v,a,gs,turn):
        b=self.b
        def field(x,A): return np.einsum('jai,ri->rja',A,x)
        slopes,vel,acc=[field(x,self.dy[:,:2]) for x in (q,v,a)]
        r,dr,ddr=[field(x,self.y[:,:3]) for x in (q,v,a)]
        for mat,f in [(r,.5*dot(slopes,slopes)),(dr,dot(slopes,vel)),(ddr,dot(vel,vel)+dot(slopes,acc))]:
            mat[:,1:,2]-=np.cumsum((f[:,1:]+f[:,:-1])*self.ds[:,0],axis=1)
        r+=b.r[:,None]*Z
        total=b.mu[:,None]*(gs[:,None,:]-ddr-2*mv(b.W,dr)-mv(b.W@b.W,r))
        if not self.cone:
            total+=b.mu[:,None]*b.r[:,None]*(b.W@b.W@Z)*(1-Z)
        out=self.outer(total)
        x,y=turn[...,1],-turn[...,0]
        z=np.sqrt(1-x*x-y*y)
        h=1/(1+z)
        bent=np.stack([1-h*x*x,-h*x*y,x,-h*x*y,1-h*y*y,y,-x,-y,z],-1).reshape(*x.shape,3,3)
        w=b.omega*b.axis
        beta=np.deg2rad(PITCH)
        spin=np.zeros_like(x)
        for step in range(12):
            L=bent@rz(spin)
            inert=-np.cross(w,mv(L@self.J@wt(L),w))
            if not self.couple: inert*=0
            moment=self.outer(np.cross(r,total)+inert)-np.cross(r,out)
            local=mv(wt(L),moment)
            curv=mv(self.compliance,local)
            du=(curv[:,1:]+curv[:,:-1])*self.ds
            S=skew(du)
            incr=E+S+.5*S@S
            frame=E
            turns=[]
            for j in range(len(b.s)-1):
                frame=frame@incr[:,j]
                turns.append(frame)
            aligned=b.p.T@np.stack(turns,axis=1)@b.p
            extra=np.arctan(-aligned[...,0,1]/aligned[...,1,1])-np.cumsum(du[...,2],axis=1)
            rhs=(local[...,2]*b.w)@b.B
            stiff=self.torsion+b.B.T@((self.stretch*b.w*dot(L[...,2],out))[...,None]*b.B)
            angles=np.linalg.solve(stiff,rhs[...,None])[...,0]@b.N.T
            angles[:,1:]+=extra
            toward=np.stack([np.cos(angles+beta),np.sin(angles+beta)],-1)
            yaxis=mv(wt(bent[...,:2,:2]@b.p[:2,:2]),toward)
            new=np.arctan(yaxis[...,1]/yaxis[...,0])
            if step>=5 and abs(new-spin).max()<2e-14:
                return new
            spin=new
        raise ValueError('torsion fixed point')
    def bow(self,q,v,a,gs,curve,twist):
        t,c=[np.einsum('jai,ri->rja',A[:,3:5],q) for A in (self.y,self.dy)]
        if twist:
            R=rz(self.spin(q,v,a,gs,t))[...,:2,:2]
            K=R@self.B@wt(R)
        else: K=self.B
        z=np.sqrt(1-dot(t,t))
        g=(1/(z+z*z)) if curve else np.zeros_like(z)
        tc=dot(t,c)
        F=mv(K,c+(g*tc)[...,None]*t)
        ft=dot(F,t)
        on_c=F-mv(self.B,c)+(g*ft)[...,None]*t
        on_t=(g*tc)[...,None]*F+(g*ft)[...,None]*c+((1+2*z)/z*g*g*tc*ft)[...,None]*t
        return sum(np.einsum('j,jai,rja->ri',self.b.w,A[:,3:5],v) for A,v in [(self.y,on_t),(self.dy,on_c)])
    def solve(self,curve=True,twist=True,axial='all'):
        op=self.linear.copy()
        if axial!='all':
            gz=self.gs[:,2]
            x=gz.mean() if axial=='mean' else 0
            op[2]+=(x-gz)[:,None,None]*(self.U.T@self.b.kw@self.U)
        m,c,k=op
        q=np.linalg.solve(matrix(op,self.d),self.drive.ravel()).reshape(-1,5)
        if not curve and not twist: return op,q
        for _ in range(12):
            v=self.d@q
            a=self.d@v
            value=self.bow(q,v,a,self.gs,curve,twist)
            res=mv(m,a)+mv(c,v)+mv(k,q)+value-self.drive
            if abs(res).max()<1e-10: break
            q-=np.linalg.solve(matrix(op,self.d),res.ravel()).reshape(q.shape)
        else: raise ArithmeticError(('wm periodic residual',abs(res).max()))
        x=np.hstack([a,v,q])[:,None,:]+1e-24j*np.eye(15)
        delta=self.bow(*np.split(x.reshape(-1,15),3,axis=1)[::-1],np.repeat(self.gs,15,axis=0),curve,twist)
        jac=delta.imag.reshape(self.nt,3,5,5).transpose(1,0,3,2)/1e-24
        return op+jac,q

if __name__=='__main__':
    w=Reduced(Periodic(),11)
    for c,t in [(False,False),(True,False),(False,True),(True,True)]:
        op,q=w.solve(c,t)
        print(c,t,floquet(op,w.e,True),flush=True)
