"""Edge frequency of saved trajectories, synthetic control and scalar time integration."""
from pathlib import Path
import numpy as np
from fit import fit,DT
D=Path(__file__).resolve().parent

def identify():
    data=np.load(D/'tip_edge.npz')
    series={k:data['B_'+k+'_base'] for k in ('native','4','8','16')}
    t=np.arange(len(series['native']))*DT
    f,z=1.097,.0047
    decay=z*2*np.pi*f/np.sqrt(1-z*z)
    series['synthetic']=(.005+.45*np.sin(2*np.pi*12.1/60*t+.1)+.003*np.cos(2*np.pi*12.1/30*t)
       +.015*np.cos(2*np.pi*.738*t+.7)*np.exp(-.021*t)+.078*np.sin(2*np.pi*f*t-.03)*np.exp(-decay*t))
    wins={}
    for a,b in [(0,120),(5,120),(10,120),(20,120),(0,60),(20,80),(40,120),(60,120)]:
        win=wins[f'{a}-{b}']={k:fit(y,slice(round(a/DT),round(b/DT)+1)) for k,y in series.items()}
        win['gap_mHz']=1000*(win['16']['f_hz']-win['native']['f_hz'])
    ranges={}
    for k in ('native','16','gap_mHz'):
        y=np.array([w[k] if k=='gap_mHz' else w[k]['f_hz']*1000 for w in wins.values()])
        ranges[k]=dict(min_mHz=y.min(),max_mHz=y.max(),width_mHz=np.ptp(y))
    return dict(windows=wins,ranges=ranges,max_width_mHz=max(x['width_mHz'] for x in ranges.values()),
        synthetic=dict(f_hz=f,zeta=z,oneP_m=.45,max_error_mHz=1000*max(abs(w['synthetic']['f_hz']-f) for w in wins.values()),
          max_abs_zeta_error=max(abs(w['synthetic']['zeta']-z) for w in wins.values())))

def alpha_pole(wn,z,h,rho):
    # State [x,v,a_alg]. The physical acceleration is -wn² x - 2 z wn v.
    am=(2*rho-1)/(rho+1)
    af=rho/(rho+1)
    g=.5-am+af
    b=.25*(1-am+af)**2
    x,v,a=np.eye(3)
    xp=x+h*v+h*h*(.5-b)*a
    vp=v+h*(1-g)*a
    r=(af*(-wn**2*x-2*z*wn*v)-am*a-(1-af)*(wn**2*xp+2*z*wn*vp))
    an=r/((1-am)+(1-af)*(wn**2*b*h*h+2*z*wn*g*h))
    A=np.stack([xp+b*h*h*an,vp+g*h*an,an])
    vals=np.linalg.eigvals(A)
    return np.log(vals[np.argmax(vals.imag)])/h

def bias(f,z):
    w=2*np.pi*f/np.sqrt(1-z*z)
    s=w*(-z+1j*np.sqrt(1-z*z))
    def midpoint(n):
        h=DT/n
        return np.log((1+s*h/2)/(1-s*h/2))/h
    modes={'native':alpha_pole(w,z,.00125,0),**{str(n):midpoint(n) for n in (4,8,16)}}
    return {k:1000*(v.imag/(2*np.pi)-f) for k,v in modes.items()}

def times(sig):
    full=sig['windows']['0-120']
    shifts={k:bias(full[k]['f_hz'],full[k]['zeta'])[k] for k in ('native','4','8','16')}
    measured={k:full[k]['f_hz'] for k in shifts}
    return dict(undamped_1p1_mHz=bias(1.1,0),at_fit_mHz=shifts,
       continuous_hz={k:measured[k]-shifts[k]/1000 for k in shifts},
       measured_vs16_mHz={k:1000*(measured[k]-measured['16']) for k in ('4','8')},
       predicted_vs16_mHz={k:shifts[k]-shifts['16'] for k in ('4','8')},
       correction_mHz=shifts['native']-shifts['16'])
if __name__=='__main__':
    sig=identify()
    print(sig['ranges'],sig['synthetic'],times(sig))
    for k,w in sig['windows'].items(): print(k,[(i,w[i]['f_hz'],w[i]['zeta']) for i in ('native','16')],w['gap_mHz'])
