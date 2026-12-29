"""Fit a decaying edge and flap oscillation together with rotor harmonics."""
import numpy as np
from scipy.optimize import least_squares

DT=.025  # output interval in s

def rms(x):
    return np.sqrt(np.mean(x*x))

def fit(y,sl):
    t=(DT*np.arange(len(y)))[sl]
    x=y[sl]
    def cs(f,alpha=0.):
        phase=2*np.pi*f*t
        return np.column_stack([np.cos(phase),np.sin(phase)])*np.exp(-alpha*t[:,None])
    periodic=np.column_stack([np.ones(len(t))]+[cs(p*12.1/60.) for p in range(1,7)])
    q,_=np.linalg.qr(periodic,mode="reduced")
    def project(v):
        return v-q@(q.T@v)
    v=project(x)
    def start(lo,hi):
        freqs=np.fft.rfftfreq(32768,DT)
        amp=abs(np.fft.rfft(v,n=32768))
        band=(freqs>lo)&(freqs<hi)
        return freqs[band][np.argmax(amp[band])]
    def waves(z):
        return np.column_stack([cs(z[0],z[1]),cs(z[2],z[3])])
    def residual(z):
        a=project(waves(z))
        return a@np.linalg.lstsq(a,v,rcond=None)[0]-v
    z0=[start(.5,.87),.02,start(.90,1.30),.03]
    sol=least_squares(residual,z0,bounds=([.50,0,.90,0],[.87,1.,1.30,1.]),x_scale="jac",
                      ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=120)
    if not sol.success:
        raise RuntimeError(sol.message)
    full=np.column_stack([periodic,waves(sol.x)])
    coef=np.linalg.lstsq(full,x,rcond=None)[0]
    c,s=coef[-2:]
    f,decay=sol.x[2:]
    wn=float(np.hypot(2*np.pi*f,decay))
    err=x-full@coef
    edge=full[:,-2:]@coef[-2:]
    return dict(f_hz=f,alpha_per_s=decay,zeta=decay/wn,fn_hz=wn/(2*np.pi),
                cos_m=c,sin_m=s,amplitude_t0_m=np.hypot(c,s),phase_t0_deg=np.degrees(np.arctan2(-s,c)),
                flap_f_hz=sol.x[0],flap_alpha_per_s=sol.x[1],oneP_amp_m=np.hypot(*coef[1:3]),
                edge_rms_m=rms(edge),residual_rms_m=rms(err),residual_over_edge=rms(err)/rms(edge),
                bounds_active=sol.active_mask.tolist(),condition=float(np.linalg.cond(full)),count=len(t))
