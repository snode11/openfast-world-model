"""Steady periodic orbit and small oscillations in the blade frame, Fourier collocation."""
import numpy as np
from scipy.linalg import solve
from beam import Beam,skew,wt,mv,dot,tensor,gram,nodal_transform,H,jac
from spectrum import T,OM,E,Z,TAU,pole,freq

def diff(nt):
    return np.fft.ifft(1j*OM*np.fft.fftfreq(nt,1/nt)[:,None]*np.fft.fft(np.eye(nt),axis=0),axis=0).real

def matrix(ops,d,s=0):
    m,c,k=ops
    nt,n,_=m.shape
    a=d+s*np.eye(nt)
    return ((a@a)[:,None,:,None]*m[:,:,None,:]+a[:,None,:,None]*c[:,:,None,:]
            +np.eye(nt)[:,None,:,None]*k[:,:,None,:]).reshape(nt*n,nt*n)

def floquet(ops,shape,detail=False):
    """Bordered Newton solve for exp(s t) p(t) with mean shape normalization."""
    nt,n=ops.shape[1:3]
    d=diff(nt)
    y=np.tile(shape,nt).astype(complex)
    y/=np.linalg.norm(y)
    row=y.copy()
    s=TAU*1.097j-.032
    for it in range(12):
        a=matrix(ops,d,s)
        dy=(d+s*np.eye(nt))@y.reshape(nt,n)
        col=(2*mv(ops[0],dy)+mv(ops[1],y.reshape(nt,n))).ravel()
        system=np.empty((len(y)+1,len(y)+1),complex)
        system[:-1,:-1]=a
        system[:-1,-1]=col
        system[-1,:-1]=row
        system[-1,-1]=0
        step=solve(system,np.r_[-a@y,1-row@y],check_finite=False)
        s+=step[-1]
        y+=step[:-1]
        if abs(step[-1])<2e-11: break
    else: raise ArithmeticError(('Floquet',s,step[-1]))
    if detail:
        err=matrix(ops,d,s)@y
        return dict(fd_hz=s.imag/TAU,fn_hz=abs(s)/TAU,zeta=-s.real/abs(s),iterations=it+1,
                    last_shift_mHz=abs(step[-1])*1000/TAU,relative_residual=np.linalg.norm(err)/np.linalg.norm(s*s*mv(ops[0],y.reshape(nt,n))))
    return s.imag/TAU

def project(ops,L):
    # Time-dependent change of variables on the right. Virtual motions use the instantaneous map.
    m,c,k=ops
    if L.ndim==2: return L.T@ops@L
    d=diff(len(m))
    ldot=(d@L.reshape(len(m),-1)).reshape(L.shape)
    lddot=(d@ldot.reshape(len(m),-1)).reshape(L.shape)
    return wt(L)@np.array([m@L,c@L+2*m@ldot,k@L+c@ldot+m@lddot])

class Periodic(Beam):
    def motion(self,q,d):
        rate=d@q
        c=q.reshape(-1,self.n,6)[:,:,3:]
        v=rate.reshape(-1,self.n,6).copy()
        v[:,:,3:]=mv(H(c),v[:,:,3:])
        v=v.reshape(q.shape)
        return v,d@v

    def dynamic(self,q,v,a,g,rotary=True,cone=True,et=True,curve=True,spin=True,short=None):
        u,t,L,e,k=self.fields(q)
        if short is not None:
            # Freeze the stress, remove the static axial extension only from the incremental arms.
            length,direction=short
            t=t-length[:,None]*direction
            e=e-mv(wt(L),length[:,None]*direction)+length[:,None]*Z
        F,M,couple=self.internal(t,L,e,k,et)
        if not curve or not spin:
            director=L[...,2]
            xy=director[...,:2]
            tz=director[...,2]
            swing=E-(director-Z*tz[...,None])[...,None]*(director-Z*tz[...,None])[...,None,:]/(1+tz)[...,None,None]
            swing[...,:2,2]=xy
            swing[...,2,:2]=-xy
            swing[...,2,2]=tz
            mat=swing@self.R0
            if not spin:
                # Keep the torsion equation; suppress the spin of the anisotropic bending axes.
                Kdiff=tensor(mat,self.C[:,3:])-tensor(L,self.C[:,3:])
                M+=mv(Kdiff,mv(L,k))
            if not curve:
                # Remove the nonlinear bow energy at fixed section spin using director variations.
                dprime=np.cross(mv(L,k),director)
                c=dprime[...,:2]
                g0=1/(tz*(1+tz))
                tc=dot(xy,c)
                R=wt(swing)@(L if spin else mat)
                D=skew(Z).T@tensor(R,self.C[:,3:])@skew(Z)
                D=D[...,:2,:2]
                f=mv(D,c+(g0*tc)[...,None]*xy)
                h=dot(f,xy)
                fc=f-mv(D,c)+(h*g0)[...,None]*xy
                ft=(g0*tc)[...,None]*f+(g0*h)[...,None]*c+((1+2*tz)/tz*g0*g0*tc*h)[...,None]*xy
                fc=fc@E[:2]
                ft=ft@E[:2]
                M-=np.cross(director,fc)
                couple-=np.cross(director,ft)+np.cross(dprime,fc)
        h=self.N@v.reshape(v.shape[:-1]+(self.n,6))
        hp=self.B@v.reshape(v.shape[:-1]+(self.n,6))
        b=self.N@a.reshape(a.shape[:-1]+(self.n,6))
        df=mv(tensor(L,self.C[:,:3]*T.damping[:3]),hp[...,:3]+np.cross(t,h[...,3:]))
        dm=mv(tensor(L,self.C[:,3:]*T.damping[3:]),hp[...,3:])
        X=self.W@self.W
        a0=X@Z
        ar=b[...,:3]+2*mv(self.W,h[...,:3])+mv(X,u)+self.r[:,None]*(a0 if cone else a0*Z)-g
        w=h[...,3:]
        alpha=b[...,3:]
        if rotary:
            alpha=alpha+mv(self.W,w)
            w=w+self.omega*self.axis
        J=tensor(L,self.mass[:,3:])
        torque=mv(J,alpha)+np.cross(w,mv(J,w))
        D=self.B.T*self.w
        A=self.N.T*self.w
        force=D@(F+df)+A@(ar*self.mu[:,None])
        moment=D@(M+dm)+A@(couple+np.cross(df,t)+torque)
        return np.concatenate([force,moment],axis=-1).reshape(force.shape[:-2]+(self.nd,))

    def dynamic_tangent(self,q,v,a,g,**opts):
        # Spatial small angles eta perturb the relative velocity by eta_dot + eta x w.
        X=nodal_transform(q)
        delta=np.zeros_like(X)
        for j,w in enumerate(v.reshape(-1,6)[:,3:]):
            i=j*6+3
            delta[i:i+3,i:i+3]=-skew(w)
        m=self.inertia(self.fields(q)[2],opts.get('rotary',True))[0]
        c=jac(lambda y:self.dynamic(q,y,a,g,**opts),v)
        k=jac(lambda y:self.dynamic(y,v,a,g,**opts),q)@X
        return m,c,k,delta,X

    def orbit(self,nt,trans=True,axial='all',static=False,initial=None,**opts):
        psi=TAU*np.arange(nt)/nt
        d=diff(nt)
        if static: d*=0
        gs=np.array([self.gravity(x) for x in psi])
        if not trans: gs[:,:2]=0
        if axial=='mean': gs[:,2]=gs[:,2].mean()
        if axial=='none': gs[:,2]=0
        q=np.zeros((nt,self.nd)) if initial is None else initial.copy()
        for it in range(14):
            v,a=self.motion(q,d)
            res=np.array([self.dynamic(x,y,z,g,**opts) for x,y,z,g in zip(q,v,a,gs)])
            m,c,k,delta,X=np.array([self.dynamic_tangent(x,y,z,g,**opts) for x,y,z,g in zip(q,v,a,gs)]).transpose(1,0,2,3)
            deltadot=(d@delta.reshape(nt,-1)).reshape(delta.shape)
            op=np.array([m,c+m@delta,k+c@delta+m@deltadot])
            if abs(res).max()<2e-5: break
            dq=solve(matrix(op,d),-res.ravel(),check_finite=False).reshape(q.shape)
            q+=mv(X,dq)
        else: raise ArithmeticError(('orbit',abs(res).max(),opts))
        return op,q,dict(max_residual=float(abs(res).max()),iterations=it+1,tip_m=q[:,-6:-3],
                      wm_tip_z=q[:,-1],g_m_per_s2=gs)
    def lifted(self,op,static=False,tw=True):
        # Axial and torsion coordinates follow the linearized static condition. Other columns unchanged.
        idx=np.arange(2,self.nd,6)
        if tw: idx=np.r_[idx,idx+3]
        keep=np.setdiff1d(np.arange(self.nd),idx)
        rows=op[2][:,idx]
        L=np.tile(np.eye(self.nd),(len(rows),1,1))
        L[:,idx[:,None],keep]=-np.linalg.solve(rows[:,:,idx],rows[:,:,keep])
        return (wt(L)@op@L if static else project(op,L)),L

if __name__=='__main__':
    b=Periodic()
    for n in (7,11,15):
        op,q,info=b.orbit(n)
        U=b.U[:,:5]
        lifted,L=b.lifted(op)
        print(n,info['max_residual'],floquet(op,b.U[:,1],True),floquet(lifted,b.U[:,1]),floquet(project(lifted,U),E5:=np.eye(5)[1]),floquet(project(op,U),E5),flush=True)
