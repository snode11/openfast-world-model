"""Offline breakdown of the edge frequency offset. Uses the files of this folder, runs no solver."""
import json
import sys
import numpy as np
import scipy
from signals import identify,times,bias,DT
from spectrum import convergence,T,PITCH,D,CASE,FST
from beam import checks
from budget import diagnose

def predict(s,bd):
    a=bd['controls']
    p=bd['path']
    full=s['windows']['0-120']
    f16=full['16']['f_hz']
    target=1.096180
    observed=full['gap_mHz']
    model,ref=a['model'],a['reference']
    lm,lr=model['fd_hz'],ref['fd_hz']
    num5=bias(lm,model['zeta'])['16']
    numref=bias(lr,ref['zeta'])['native']
    shifts={r['name']:r['shift_mHz'] for r in p[1:]}
    assert abs(sum(shifts.values())-1000*(lr-lm))<1e-8
    num=numref-num5
    net=sum(shifts.values())+num
    pred=f16+net/1000
    direct=lr+numref/1000
    err=1000*(pred-target)
    rest=1000*(pred-full['native']['f_hz'])
    groups={'truncation':-shifts['modes'],'extension':-shifts['stretch'],
       'prestress':-sum(shifts[k] for k in ['pressure','shear','lever']),
       'bent':-sum(shifts[k] for k in ['drop_wm_spin','drop_wm_curve','precone','gravity','rotary','periodic','damping_axes']),
       'integration':-num,'unexplained':rest}
    assert abs(sum(groups.values())-observed)<1e-8
    key=groups['truncation']+groups['extension']
    return dict(measured_gap_mHz=observed,model_mHz=num5,native_mHz=numref,
        time_correction_mHz=num,structure_correction_mHz=sum(shifts.values()),
        total_correction_mHz=net,predicted_hz=pred,criterion_target_hz=target,
        error_to_target_mHz=err,error_to_refit_mHz=rest,
        direct_hz=direct,direct_error_mHz=1000*(direct-target),
        model_predicted_hz=lm+num5/1000,model_vs_fit_mHz=1000*(lm-f16)+num5,
        main_mHz=key,main_pct=100*key/observed,explained_pct=-100*net/observed,
        groups={k:dict(mHz=v,percent=100*v/observed) for k,v in groups.items()})

def json_value(v):
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    raise TypeError(type(v))

def main():
    assert (D/'criteria.md').exists()
    rho=float(next(x for x in FST.read_text().splitlines() if ' AirDens ' in x).split()[0])
    s=identify()
    timing=times(s)
    linear=convergence()
    val=checks()
    r=dict(inputs=dict(case='near-zero air density, healthy blade',wind_mps=18,rotor_rpm=T.speed,pitch_deg=PITCH,precone_deg=T.cone,
        tilt_deg=T.tilt,density_kg_m3=rho,gravity=T.gravity,driver_dt=DT,native_dt=.00125,native_rhoinf=0,
        python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),
        identification=s,time=timing,linear=linear,validation=val)
    if not (val['a_pass'] and val['b_pass']):
        (D/'results.json').write_text(json.dumps(r,default=json_value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
        raise ArithmeticError('Reference gate failed')
    bd=r['budget']=diagnose()
    f=r['prediction']=predict(s,bd)
    if s['max_width_mHz']>.1: verdict='无法判断'
    elif abs(f['error_to_target_mHz'])<=.1: verdict='已解释清楚'
    elif any(x['major'] for x in bd['paired'].values()): verdict='部分解释'
    else: verdict='无法判断'
    r['verdict']=verdict
    r['primary_groups']=[k for k,x in bd['paired'].items() if x['major'] and k not in ('mode10','pair')]
    (D/'results.json').write_text(json.dumps(r,default=json_value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print(verdict,r['primary_groups'],f,flush=True)
    from report import write
    write(r)
if __name__=='__main__': main()
