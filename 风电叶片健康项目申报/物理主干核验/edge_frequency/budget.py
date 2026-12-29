"""Matched interventions, telescoping frequency budget and independent cross-checks."""
import numpy as np
from spectrum import T,TAU,OM,E,Z,CASE,full_matrix,parked,freq,skew
from beam import gram,wt,mv,tensor
from periodic import Periodic,project,floquet,diff
from reduced import Reduced

def pack(b,qs,gs,**opts):
    out=[]
    for q,g in zip(qs,gs):
        m,c,k,r=b.tangent(q,g,**opts)
        out.append((m,c+r,k))
    return np.stack(out,axis=1)

def straight(b,w):
    """Fifth order axial solution before/after length feedback. Keep the spin operator in the tangent."""
    gs=w.gs
    gz=gs[:,2]
    ix=np.arange(2,b.nd,6)
    X=b.W@b.W
    load=(gz[:,None]-b.r*X[2,2])@(b.N*(b.w*b.mu)[:,None])
    def state(frac):
        q=np.zeros((len(gs),b.nd))
        A=(b.K+frac*b.spin)[np.ix_(ix,ix)]
        q[:,ix]=np.linalg.solve(A,load.T).T
        return q
    q0=state(0)
    q1=state(1)
    force=(q0[:,ix]@b.B.T)*b.C[:,2]
    slope=b.D[:,:2]
    shear=slope+(skew(Z)@b.A[:,3:])[:,:2]
    pressure=np.zeros_like(w.raw)
    shear_op=np.zeros_like(w.raw)
    for j,line in enumerate(force):
        pressure[2,j]=gram(slope,b.w*line,slope)-b.kt-gz[j]*b.kw
        shear_op[2,j]=-gram(shear,b.w*line,shear)
    op0=pack(b,q0,gs,rotary=False)
    op1=pack(b,q1,gs,rotary=False)
    aligned=w.raw.copy()
    aligned[1]=b.gyro+b.damping(np.tile(Z,(len(b.s),1)),b.R0)
    stress=aligned+pressure+shear_op
    return aligned,pressure,shear_op,op0-stress,op1-op0,op1,q1

def ablate(b,op,q,gs,what):
    v,a=b.motion(q,diff(len(q)))
    out=op.copy()
    for j,(x,y,z,g) in enumerate(zip(q,v,a,gs)):
        if what=='stretch':
            _,t,L,e,k=b.fields(x)
            kw={'short':(e[:,2],L[...,2])}
        elif what=='rotary': kw={'rotary':False}
        else: raise ValueError(what)
        m,c,k,delta,_=b.dynamic_tangent(x,y,z,g,**kw)
        out[2,j]=k+c@delta
        out[1,j]=c+m@delta
    # d(delta)/dt is unchanged and is shared by both operators.
    delta=np.array([b.dynamic_tangent(x,y,z,g)[3] for x,y,z,g in zip(q,v,a,gs)])
    out[2]+=out[0]@(diff(len(q))@delta.reshape(len(q),-1)).reshape(delta.shape)
    return out

def model_source(b,w):
    # The implementation stores flap 3 before edge 2. Compare after ordering and fixing tip signs.
    text=(CASE/'model_structure.txt').read_text().splitlines()
    def take(label):
        i=text.index(label)+1
        return np.array([x.split() for x in text[i:i+5]],float)
    u=w.U[:,[0,1,2,4,3]]
    u=u*np.sign(u[[-6,-5,-6,-6,-5],np.arange(5)])
    c=b.damping(np.tile(Z,(len(b.s),1)),b.modelR)
    from spectrum import CONE
    terms=dict(c0=c,k0=b.K,kt=b.kt/(OM*np.cos(CONE))**2,kw=b.kw)
    for i,x in enumerate('xyz'):
        for j,y in enumerate('xyz'):
            terms['pair '+x+y]=b.block(np.outer(E[i],E[j]))
    return {k:np.max(abs(u.T@m@u-take(k)))/np.max(abs(take(k))) for k,m in terms.items()}

def verify_extension(b,w,stretch,base):
    # Straight, loaded, unsheared equilibrium. Expansion of the spatial weak form retaining N.
    P=skew(Z)@b.A[:,3:]
    H=b.D[:,:3]+P
    K=tensor(b.R0,b.C[:,:3])
    A=b.K[2::6,2::6]
    allparts=[]
    for g in w.gs:
        rhs=b.N.T@((g[2]-b.r*(b.W@b.W)[2,2])*b.mu*b.w)
        e=b.B@np.linalg.solve(A,rhs)
        cross=gram(H,b.w*e,K@P)
        quad=gram(P,b.w*e*e,K@P)
        lever=-gram(P,b.w*e*e*b.C[:,2],P)
        et=gram(b.D[:,5:],b.w*e*b.C[:,3:5].sum(1),b.D[:,5:])
        allparts.append([cross+cross.T,quad,lever,et])
    pieces=np.array(allparts)
    err=abs(pieces.sum(1)-stretch[2]).max()/abs(stretch[2]).max()
    v=base.copy()
    vals=[floquet(v,w.e)]
    for part in pieces.transpose(1,0,2,3):
        v[2]+=w.U.T@part@w.U
        vals.append(floquet(v,w.e))
    return dict(relative_K_residual=err,cross_quadratic_stress_et_mHz=np.diff(vals)*1000,
             mean_strain_at_stations=(np.linalg.solve(A,b.N.T@((w.gs[:,2].mean()-b.r*(b.W@b.W)[2,2])*b.mu*b.w))@b.B.T),
             K_only_mHz=1000*(vals[-1]-vals[0]),ordered_hz=vals)

def diagnose(nt=11):
    b=Periodic()
    w=Reduced(b,nt)
    gs=w.gs
    u=w.U
    e=w.e
    uf=b.U[:,1]
    def low(x): return floquet(x,e)
    def high(x): return floquet(x,uf)
    def embed(x):
        f=b.M@u
        return f@x@f.T
    def reduced(x): return project(x,u)
    def lift(x): return b.lifted(x)[0]
    def mHz(x,y): return (x-y)*1000
    def rot(kw): return b.orbit(nt,**kw)[0]
    def wm(kw): return Reduced(b,nt,**kw).solve()[0]
    base,qw=w.solve()
    curve=w.solve(twist=False)[0]
    spin=w.solve(curve=False)[0]
    full,q,info=b.orbit(nt)
    ref=lift(full)
    no_rot=rot(dict(rotary=False))
    no_bend=rot(dict(trans=False))
    f5=low(base)
    fr=high(full)
    L0,pressure,shear,stretch,lever,line,qline=straight(b,w)
    off_static=rot(dict(static=True,rotary=False,trans=False))
    gravity_static=rot(dict(static=True,rotary=False,cone=False))
    both_static=rot(dict(static=True,rotary=False))
    full_static,qstatic,info_static=b.orbit(nt,static=True)
    allwm=w.raw+embed(base-w.linear)
    f30=high(allwm)
    chk={'model':floquet(base,e,True),'reference':floquet(full,uf,True),
        'periodic':info,'static':info_static,'static0':b.summary(qstatic[0],gs[0]),
        'no_g':b.summary(b.static(np.zeros(3)),np.zeros(3)),
        'lift_error_mHz':mHz(high(ref),fr),'plain_five_hz':low(reduced(full)),
        'reduced_ref_hz':low(reduced(ref)),'extended_model_hz':f30,
        'model_linear_hz':low(w.linear),'linear_all_hz':high(w.raw),
        'straight_mean_tip_extension_m':qline[:,-4].mean(),
        'static_phase_fd_hz':[freq(*x) for x in full_static.transpose(1,0,2,3)],
        'model_static_phase_fd_hz':[freq(*x) for x in base.transpose(1,0,2,3)]}
    # The 2-10 component is extracted from 2 Omega x on translations, not from material damping.
    v=b.U[:,[1,9]]
    P=b.M@v
    G=P@(v.T@b.gyro@v)@P.T
    pair=np.zeros_like(full)
    pair[1]=G
    chk.update(pair_removed_model_hz=high(allwm-pair),pair_removed_ref_hz=high(full-pair),
       ten_removed_model_hz=floquet(project(allwm,np.delete(b.U,9,axis=1)),np.eye(29)[1]),
       ten_removed_ref_hz=floquet(project(ref,np.delete(b.U,9,axis=1)),np.eye(29)[1]),
       model_plus10_hz=floquet(project(allwm,b.U[:,[0,1,2,3,4,9]]),np.eye(6)[1]),
       ref_lock_dynamic_torsion_hz=floquet(project(ref,np.delete(np.eye(b.nd),np.arange(5,b.nd,6),axis=1)),
          np.delete(uf,np.arange(5,b.nd,6))),
       no_rotary_hz=high(no_rot),no_trans_gravity_hz=high(no_bend))
    rows={}
    def record(name,x,y,left=f5,right=fr):
        add=mHz(x,left)
        remove=mHz(y,right)
        rows[name]=dict(add_mHz=add,remove_mHz=remove,
           major=bool(abs(add)>=.1 and abs(remove)>=.1 and add*remove<0),
           five_before_hz=left,five_after_hz=x,ref_before_hz=right,ref_after_hz=y)
    def added(d): return low(base+reduced(d))
    record('modes',f30,low(reduced(ref)))
    record('mode10',chk['model_plus10_hz'],chk['ten_removed_ref_hz'])
    record('pair',f30,high(ref-pair),chk['pair_removed_model_hz'])
    record('pressure',added(pressure),high(ref-pressure))
    record('shear',added(shear),high(ref-shear))
    record('stretch',added(stretch),high(ablate(b,full,q,gs,'stretch')))
    record('lever',added(lever),high(ref-lever))
    rot0=pack(b,np.zeros_like(q),gs,rotary=True)-pack(b,np.zeros_like(q),gs,rotary=False)
    record('rotary',added(rot0),high(ablate(b,full,q,gs,'rotary')))
    # The second rotary contrast includes the change of equilibrium and torsional feedback.
    no_couple=wm(dict(couple=False))
    record('rotary_total',added(rot0),high(no_rot),low(no_couple))
    # Isolate the two transverse loads at fixed axial weight and spin, including their cross effect separately.
    no_cone_static=rot(dict(static=True,cone=False))
    no_trans_static=rot(dict(static=True,trans=False))
    record('precone_static',added(lift(off_static)-lift(line)),high(no_cone_static),right=high(full_static))
    record('gravity_static',added(lift(gravity_static)-lift(line)),high(no_trans_static),right=high(full_static))
    for label,kw in [('precone',{'cone':False}),('gravity',{'trans':False})]:
        other=wm(kw)
        alt=rot(kw) if label=='precone' else no_bend
        record(label+'_forcing',f5,high(alt),low(other))
        # Exchange the full load-dependent tangent for the existing WM response to that load.
        dw=base-other
        dr=ref-lift(alt)
        record(label+'_excess',low(base+reduced(dr)-dw),high(ref-dr+embed(dw)))
    for name,opt in [('gravity_variable','mean'),('gravity_axial','none')]:
        without=w.solve(axial=opt)[0]
        record(name,f5,high(rot(dict(axial=opt))),low(without))
    record('curvature',f5,high(rot(dict(curve=False))),low(spin))
    record('section_spin',f5,high(rot(dict(spin=False))),low(curve))
    record('dynamic_equilibrium',added(lift(full)-lift(full_static)),high(full_static))
    chk['axial_check']=verify_extension(b,w,stretch,base)
    chk['model_source_check']=model_source(b,w)
    chk['convergence']={}
    for count in (7,15):
        wm0=Reduced(b,count)
        o0=wm0.solve()[0]
        r0,q0,detail=b.orbit(count)
        hi=floquet(r0,uf)
        lo=floquet(o0,e)
        chk['convergence'][str(count)]=dict(model_fd_hz=lo,reference_fd_hz=hi,
             correction_delta_mHz=mHz(hi-lo,fr-f5),residual=detail['max_residual'])
    chk['modal_ordinal']=[dict(modes=i,model_hz=floquet(project(allwm,b.U[:,:i]),np.eye(i)[1]),
             ref_hz=floquet(project(ref,b.U[:,:i]),np.eye(i)[1])) for i in range(5,b.nd+1)]
    chk['et_removed_hz']=high(rot(dict(et=False)))
    no_et=Reduced(b,nt)
    no_et.stretch*=0
    record('extension_torsion',f5,chk['et_removed_hz'],low(no_et.solve()[0]))
    # Release the residual twist after static condensation, retaining five transverse coordinates.
    # A dynamic correction to the WM tangent is built from the GE oscillation blocks only.
    torsion=np.eye(b.nd)[:,5::6]
    V=np.column_stack([u,torsion])
    test=project(ref,V)
    test[:,:,:5,:5]=base
    record('torsion_dynamics',floquet(test,np.eye(test.shape[-1])[1]),chk['ref_lock_dynamic_torsion_hz'])
    chk['phase_deg']=360*np.arange(nt)/nt
    chk['axis_zero_tip_y_difference_mm']=1000*(qstatic[0,-5]-np.load(CASE.parent/'tip_edge.npz')['B_native_base'][0])
    chk['static_crosscheck']=dict(max_abs_tangent_difference=float(np.max(abs(pack(b,qstatic,gs)-full_static))),
      rel_tangent_difference=float(np.max(abs(pack(b,qstatic,gs)-full_static))/np.max(abs(full_static))))
    g=b.gravity(np.pi)
    opp=b.summary(b.static(g),g)['fd_hz']
    zero=chk['static0']['fd_hz']
    chk['gravity_extrema']=dict(zero_hz=zero,opposite_hz=opp,span_mHz=mHz(opp,zero))

    chk['five_lifted_plus10_hz']=floquet(project(ref,b.U[:,[0,1,2,3,4,9]]),np.eye(6)[1])
    chk['low_no_couple_hz']=low(no_couple)
    chk['wm_no_curve_hz']=low(spin)
    chk['wm_no_spin_hz']=low(curve)
    chk['wm_no_gz_hz']=rows['gravity_axial']['five_before_hz']
    chk['ref_no_gz_hz']=rows['gravity_axial']['ref_after_hz']
    # An additive path replaces the WM bending law once, then builds the GE tangent on the same mesh.
    path=[('five',f5),('drop_wm_spin',low(curve)),('drop_wm_curve',low(w.linear)),
          ('modes',high(w.raw)),('damping_axes',high(L0)),('pressure',high(L0+pressure)),
          ('shear',high(L0+pressure+shear)),('stretch',high(line-lever)),('lever',high(line)),
          ('precone',high(off_static)),('gravity',high(both_static)),('rotary',high(full_static)),
          ('periodic',fr)]
    budgets=[dict(name=k,hz=x,shift_mHz=mHz(x,path[j-1][1]) if j else 0.) for j,(k,x) in enumerate(path)]
    chk['alternative_static_order_mHz']=dict(gravity_first=mHz(high(gravity_static),high(line)),
                                             cone_last=mHz(high(both_static),high(gravity_static)))
    # Axial pole elimination on the linear system, with a static high-frequency denominator.
    j=9
    F=b.U[:,j]
    v=u.T@b.gyro@F
    k=F@b.base@F
    extra=np.outer(v,v)/k
    trial=base.copy()
    trial[0]+=extra
    chk['schur']=dict(M22=extra[1,1],stiffness=k,fd_hz=low(trial),shift_mHz=mHz(low(trial),f5))
    combined=trial+reduced(stretch+lever+shear+pressure)
    chk['schur']['with_preload_terms_hz']=low(combined)
    chk['schur']['with_preload_terms_mHz']=mHz(low(combined),f5)
    run=(CASE/'running_matrices.yaml').read_text()
    kr,mr=[full_matrix(run,key)[6:,6:] for key in ('K_BD','M_BD')]
    chk['running_summary']=dict(symmetric_solver_hz=parked(kr,mr)[1],
            upper_triangle_hz=parked(kr.T,mr.T)[1],
            K_relative_asymmetry=np.max(abs(kr-kr.T))/np.max(abs(kr)),
            K_parked_relative_asymmetry=np.max(abs(b.K-b.K.T))/np.max(abs(b.K)),
            ordinary_eig_hz=freq(mr,0*mr,kr))
    return dict(controls=chk,paired=rows,path=budgets)
if __name__=='__main__':
    r=diagnose()
    for k,v in r['paired'].items(): print(k,v['add_mHz'],v['remove_mHz'])
    for v in r['path']: print(v)
    print({k:v for k,v in r['controls'].items() if k not in ('static','periodic')})
