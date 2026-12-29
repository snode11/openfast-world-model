"""One clamped BeamDyn spectral element. Nodal rotations are WM vectors relative to the root.
Virtual motions and angular velocities are spatial vectors resolved in the spinning frame.
"""
import numpy as np
from spectrum import Mesh,TAU,T,Z,E,skew,rz,pole,parked
from signals import alpha_pole

def wt(x):
    return x.swapaxes(-1,-2)
def mv(m,x):
    return (m@x[...,None])[...,0]
def dot(a,b):
    return (a*b).sum(axis=-1)
def rot(c):
    X=skew(c)
    s=dot(c,c)[...,None,None]/16
    return E+((1-s)*X+.5*X@X)/(1+s)**2
def H(c):
    s=dot(c,c)[...,None,None]/16
    return ((1-s)*E+.5*skew(c)+c[...,None]*c[...,None,:]/8)/(1+s)**2
def tensor(R,diagonal):
    return (R*diagonal[...,None,:])@wt(R)
def gram(A,w,B):
    return (wt(A)@(w[:,None,None]*B)).sum(axis=0)
def jac(fn,q):
    return fn(q+1e-24j*np.eye(q.size)).imag.T/1e-24
def nodal_transform(q):
    r=q.reshape(-1,6)[:,3:]
    X=np.eye(q.size)
    for j,h in enumerate(np.linalg.inv(H(r))):
        a=6*j+3
        X[a:a+3,a:a+3]=h
    return X

class Beam(Mesh):
    def fields(self,q):
        y=q.reshape(q.shape[:-1]+(self.n,6))
        a=self.N@y
        d=self.B@y
        c=a[...,3:]
        R=rot(c)
        L=R@self.R0
        t=Z+d[...,:3]
        e=mv(wt(L),t-R[...,2])
        k=mv(wt(L),mv(H(c),d[...,3:]))
        return a[...,:3],t,L,e,k

    def internal(self,t,L,e,k,et=True):
        f=e*self.C[:,:3]
        m=k*self.C[:,3:]
        if et:
            cet=self.C[:,3]+self.C[:,4]
            f[...,2]+=.5*cet*k[...,2]**2
            m[...,2]+=cet*e[...,2]*k[...,2]
        F=mv(L,f)
        return F,mv(L,m),np.cross(F,t)

    def residual(self,q,g,rotary=True,et=True):
        u,t,L,e,k=self.fields(q)
        F,M,couple=self.internal(t,L,e,k,et)
        J=tensor(L,self.mass[:,3:])
        a=mv(self.W@self.W,u+self.r[:,None]*Z)-g
        v=self.omega*self.axis
        torque=np.cross(v,mv(J,v)) if rotary else 0.
        D=self.B.T*self.w
        A=self.N.T*self.w
        force=D@F+A@(a*self.mu[:,None])
        moment=D@M+A@(couple+torque)
        return np.concatenate([force,moment],axis=-1).reshape(q.shape)

    def static(self,g,rotary=True,et=True,start=None):
        q=np.zeros(self.nd) if start is None else start.copy()
        fn=lambda x:self.residual(x,g,rotary,et)
        for _ in range(18):
            r=fn(q)
            if max(abs(r))<2e-5: break
            q-=np.linalg.solve(jac(fn,q),r)
        if max(abs(fn(q)))>=2e-5: raise ValueError(('equilibrium residual',max(abs(fn(q)))))
        return q
    def inertia(self,L,rotary=True):
        J=tensor(L,self.mass[:,3:])
        A=self.A[:,3:]
        M=gram(A,self.w,J@A)+self.block(E)
        v=self.axis*self.omega
        G=self.gyro.copy()
        if rotary:
            G+=gram(A,self.w,(J@self.W+self.W@J-skew(mv(J,v)))@A)
        return M,G
    def damping(self,t,L):
        D=self.D[:,:3]+skew(t)@self.A[:,3:]
        B=self.D[:,3:]
        return (gram(D,self.w,tensor(L,self.C[:,:3]*T.damping[:3])@D)
               +gram(B,self.w,tensor(L,self.C[:,3:]*T.damping[3:])@B))
    def tangent(self,q,g,rotary=True,et=True):
        u,t,L,e,k=self.fields(q)
        K=jac(lambda x:self.residual(x,g,rotary,et),q)@nodal_transform(q)
        M,G=self.inertia(L,rotary)
        return M,G,K,self.damping(t,L)
    def summary(self,q,g):
        m,c,k,b=self.tangent(q,g)
        p=pole(m,c+b,k)
        u,t,L,e,curv=self.fields(q)
        r=self.residual(q,g)
        return dict(tip_m=q[-6:-3],tip_wm=q[-3:],stretch_integral_m=self.w@e[:,2],
            tip_twist_rad=2*np.arctan(2*q[-1]/(4-q[-3:]@q[-3:]/4)),
            max_force_residual_N=abs(r.reshape(-1,6)[:,:3]).max(),
            max_moment_residual_Nm=abs(r.reshape(-1,6)[:,3:]).max(),
            fd_hz=p.imag/TAU,fn_hz=abs(p)/TAU,zeta=-p.real/abs(p),
            undamped_hz=pole(m,c,k).imag/TAU)

def checks():
    out={}
    for n,beta in [(5,0),(11,0)]:
        st=Beam(n,beta,omega=0.)
        M,G,K,B=st.tangent(np.zeros(st.nd),np.zeros(3))
        f=parked(K,M)
        check=out[f'parked_{n}']=dict(refinement=st.refine,stations=len(st.s),rebuilt_hz=f,archive_hz=st.park,
            max_relative_freq_error=np.max(abs(f/st.park-1)),edge_delta_mHz=1000*(f[1]-st.park[1]),
            K_rel_peak=np.max(abs(K-st.K))/np.max(abs(st.K)),M_rel_peak=np.max(abs(M-st.M))/np.max(abs(st.M)))
    out['a_pass']=bool(np.allclose(out['parked_5']['rebuilt_hz'],out['parked_5']['archive_hz'],rtol=1e-6,atol=0))
    b=Beam(11,0)
    g=np.zeros(3)
    q=b.static(g)
    check=out['rotating_11']=b.summary(q,g)
    fn=check['fn_hz']
    check['alpha_fn_hz']=abs(alpha_pole(fn*TAU,check['zeta'],.0025,.8))/TAU
    check['archive_fn_hz']=1.090746
    for key in ('fn_hz','undamped_hz','alpha_fn_hz'):
        check[key+'_error_mHz']=1000*(check[key]-check['archive_fn_hz'])
    out['b_pass']=bool(abs(check['fn_hz_error_mHz'])<=.10)
    return out
if __name__=='__main__':
    results=checks()
    for key,row in results.items():
        print(key,{k:v for k,v in row.items() if k not in ('rebuilt_hz','archive_hz')} if isinstance(row,dict) else row)
    if results['a_pass'] and results['b_pass']:
        b=Beam()
        for g in (np.zeros(3),b.gravity(0),b.gravity(np.pi/2)):
            q=b.static(g)
            print(g,b.summary(q,g))
