"""Fixed-root spectra in the parked basis. SI, angular velocities in rad/s."""
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.linalg import eigh,eigvals
from scipy.special import roots_jacobi
from numpy.polynomial.legendre import legvander,legder
D=Path(__file__).resolve().parent
ROOT=D.parents[2]
sys.path.insert(0,str(ROOT/'glue-codes/fast-farm/world_model'))
from build_physics import Turbine,full_matrix
CASE=D/'case'
ARCH=D.parents[1]/'模态核验数据/停机模态复算.zip'
FST=CASE/'FarmInputs/FFTest_WT1.fst'
ED=CASE/'FarmInputs/NRELOffshrBsline5MW_Onshore_ElastoDyn_8mps.dat'
T=Turbine(FST)
PITCH=float(next(row for row in ED.read_text().splitlines() if 'BlPitch(1)' in row).split()[0])
CONE,TILT=np.deg2rad([T.cone,T.tilt])
TAU=2*np.pi
OM=TAU*T.speed/60
E=np.eye(3)
Z=E[2]
def skew(x):
    return np.cross(np.broadcast_to(x[...,None,:],x.shape[:-1]+(3,3)),E).swapaxes(-1,-2)
def rz(b):
    c,s=np.cos(b),np.sin(b)
    return E+s[...,None,None]*skew(Z)+(1-c)[...,None,None]*(skew(Z)@skew(Z))
def basis(n):
    return np.r_[-1,roots_jacobi(n-1,1,1)[0],1]
def shapes(nodes,at):
    n=len(nodes)-1
    B=np.linalg.inv(legvander(nodes,n))
    return legvander(at,n)@B,legvander(at,n-1)@legder(B)*2/T.length

def pole(m,c,k):
    n=len(k)
    A=np.zeros((2*n,2*n))
    A[:n,n:]=np.eye(n)
    A[n:]=np.linalg.solve(m,-np.hstack((k,c)))
    v=eigvals(A)
    return v[np.argmin(abs(v-1.1j*TAU))]
def freq(m,c,k):
    return pole(m,c,k).imag/TAU
def parked(k,m):
    return np.sqrt(eigh(k,m,eigvals_only=True))/TAU
def wprod(a,w,b):
    return a.T@(w[:,None]*b)

class Mesh:
    def __init__(self,n=5,pitch=PITCH,omega=OM):
        self.n=n
        self.nd=6*n
        self.omega=omega
        self.p=rz(np.deg2rad(pitch))
        self.axis=self.p@[np.cos(CONE),0,np.sin(CONE)]
        self.W=skew(self.axis*omega)
        with ZipFile(ARCH) as z:
            hdr=z.read(f'single/{n}/healthy.sum.yaml').decode()
        refine=int(next(x for x in hdr.splitlines() if x.startswith('FE_mesh_refinement_factor:')).split()[1])
        self.refine=refine
        self.K,self.M=[full_matrix(hdr,k)[6:,6:] for k in ('K_BD','M_BD')]
        self.lam,self.U=eigh(self.K,self.M)
        self.park=np.sqrt(self.lam)/TAU
        self.nodes=basis(n)
        x=np.arange((len(T.eta)-1)*refine+1)/refine
        eta=np.interp(x,np.arange(len(T.eta)),T.eta)
        self.s=eta*T.length
        self.r=self.s+T.hub
        self.w=(np.diff(self.s,prepend=self.s[0])+np.diff(self.s,append=self.s[-1]))/2
        N,B=shapes(self.nodes,2*eta-1)
        self.N,self.B=N[:,1:],B[:,1:]
        self.A=np.kron(self.N,np.eye(6)).reshape(-1,6,self.nd)
        self.D=np.kron(self.B,np.eye(6)).reshape(-1,6,self.nd)
        def interp(tab):
            assert not np.any(tab*(1-np.eye(6)))
            return np.array([np.interp(eta,T.eta,col) for col in tab.diagonal(axis1=1,axis2=2).T]).T
        self.C=interp(T.section_stiffness)
        self.mass=interp(T.section_mass)
        self.mu=self.mass[:,0]
        # The geometry polynomial is capped at degree 6. Rotations are relative to the element root.
        g=basis(min(n,6))
        H=shapes(g,2*T.span/T.length-1)[0]
        co=np.r_[T.twist[0],np.linalg.lstsq(H[:,1:-1],T.twist-H[:,[0,-1]]@T.twist[[0,-1]],rcond=None)[0],T.twist[-1]]
        theta=-shapes(g,self.nodes)[0]@co
        self.R0=rz(theta[0]+4*np.arctan(N@np.tan((theta-theta[0])/4)))
        self.modelR=rz(4*np.arctan(N@np.tan(theta/4)))
        self.kt=self.tension(self.r)*omega**2*np.cos(CONE)**2
        self.kw=self.tension(np.ones_like(self.s))
        self.spin=self.block(self.W@self.W)
        self.gyro=self.block(2*self.W)
        self.base=self.K+self.kt+self.spin

    def gravity(self,psi):
        t,c=TILT,CONE
        return -T.gravity*(self.p@(np.sin(t)*np.array([np.cos(c),0,np.sin(c)])+
              np.cos(t)*np.array([-np.sin(c)*np.cos(psi),np.sin(psi),np.cos(c)*np.cos(psi)])))
    def block(self,Y):
        S=np.zeros((6,6))
        S[:3,:3]=Y
        return np.kron(self.M[::6,::6],S)
    def tension(self,acc):
        # Trapezoidal outboard integration as a triangular operator.
        segment=np.diff(self.s)*.5
        L=np.triu(np.ones((len(self.s),len(segment))))
        force=L@(segment*((self.mu*acc)[:-1]+(self.mu*acc)[1:]))
        return np.kron(wprod(self.B,self.w*force,self.B),np.diag([1,1,0,0,0,0]))
    def energy(self,i):
        v=self.U[:,i]
        y=(v*(self.M@v)).reshape(-1,6).sum(axis=0)
        return dict(axial_pct=100*y[2],torsion_pct=100*y[5],transverse_pct=100*y[[0,1,3,4]].sum(),
                    transverse_translation_pct=100*y[:2].sum(),bending_rotation_pct=100*y[3:5].sum())

def convergence():
    mesh=Mesh()
    u=mesh.U
    m,g,k=[u.T@a@u for a in (mesh.M,mesh.gyro,mesh.base)]
    def test(idx,G=g,K=k):
        s=np.ix_(idx,idx)
        return freq(m[s],G[s],K[s])
    first=list(range(5))
    rows=[]
    for i in range(1,mesh.nd):
        idx=list(range(i+1))
        hz=test(idx)
        link=g.copy()
        link[i,1]=link[1,i]=0.
        rows.append(dict(mode=i+1,hz=hz,increment_mHz=1000*(hz-rows[-1]['hz']) if rows else None,
                    parked_hz=mesh.park[i],no_gyro_hz=test(idx,0*g),g_edge_per_s=g[1,i],**mesh.energy(i),
                    only_extra_mode_hz=test(first+[i]) if i>=5 else None,
                    disable_pair_all_hz=test(range(mesh.nd),link)))
    hit=max(rows[4:],key=lambda row:abs(row['increment_mHz']))
    i=hit['mode']-1
    axis=[]
    for b in range(3):
        a=mesh.block(2*skew(E[b]*mesh.axis[b]*OM))
        axis.append(float(u[:,1]@a@u[:,i]))
    opposite=Mesh(pitch=-PITCH)
    return dict(rows=rows,key_mode=hit,axis=mesh.axis,pair_by_rotation_axis_per_s=axis,
      parked_five_hz=test(first,0*g,np.diag(mesh.lam)),parked_all_hz=mesh.park[1],
      five_hz=test(first),all_hz=test(range(mesh.nd)),no_gyro_five_hz=test(first,g*0),
      no_gyro_all_hz=test(range(mesh.nd),g*0),all_minus_five_mHz=1000*(rows[-1]['hz']-rows[3]['hz']),
      key_pair_recovery_mHz=1000*(hit['disable_pair_all_hz']-rows[-1]['hz']),
      other_pitch_sign_hz=freq(*(u[:,:5].T@a@u[:,:5] for a in (mesh.M,opposite.gyro,opposite.base))))
if __name__=='__main__':
    out=convergence()
    print({k:v for k,v in out.items() if k!='rows'})
    for row in out['rows'][:15]: print(*[row[k] for k in ('mode','parked_hz','hz','increment_mHz','g_edge_per_s','axial_pct','torsion_pct')])
