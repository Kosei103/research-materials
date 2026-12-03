"""Common theory for phase, optimal-common, and fixed homodyne angles.

Zero detuning, unit measurement efficiency, vacuum optical input; vacuum
quadrature variance is one. Equations match sim39/sim44 without importing them.
"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Physics:
    Gamma: float = 1.1 * 2 * np.pi * 1e-19
    Temp: float = 1.0
    epsilon: float = 156839 / (96800 * np.pi)
    Omega: float = 0.4 * 2 * np.pi * 1e-3
    omega_c: float = 2 * np.pi * 2.818e14
    ell: float = 0.1
    kappa: float = 2 * 299792458 / 0.1
    m: float = 1e-3
    g_fb: float = 5e-3
    omega_fb_over_Omega: float = 10.0

    @property
    def omega_fb(self):
        return self.omega_fb_over_Omega * self.Omega

    def validate(self):
        if any(not np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("All physics values must be finite")
        if not 0 <= self.epsilon < 1 or self.Temp < 0:
            raise ValueError("Require 0 <= epsilon < 1 and Temp >= 0")
        for name in ("Gamma", "Omega", "omega_c", "ell", "kappa", "m", "g_fb", "omega_fb_over_Omega"):
            if getattr(self, name) <= 0:
                raise ValueError(f"physics.{name} must be positive")


def build_modes(physics, power, angle="optimal", theta_rad=None, offset_rad=0.0):
    """The same actual homodyne angle is applied to both normal modes."""
    physics.validate()
    if not np.isfinite(power) or power <= 0:
        raise ValueError("power_W must be finite and positive")
    modes = []
    for label, wm in (("common", physics.Omega), ("difference", physics.Omega*np.sqrt(1-physics.epsilon))):
        gm = np.sqrt(physics.omega_c*power/(physics.m*wm*physics.ell**2*physics.kappa))
        nth = 2*np.pi*2.083*1e10*physics.Temp/wm
        xi = 16*gm**2/(physics.kappa*wm)
        zeta = 2*physics.Gamma*(2*nth+1)/wm + xi
        modes.append(dict(label=label, omega_m=wm, gm=gm, nth=nth, xi=xi,
                          zeta=zeta, theta_opt_native=-0.5*np.arctan(2/zeta)))
    if angle == "phase":
        theta = np.pi/2
    elif angle == "optimal":
        theta = modes[0]["theta_opt_native"] + offset_rad
    elif angle == "fixed" and theta_rad is not None:
        theta = float(theta_rad)
    else:
        raise ValueError("angle must be phase, optimal, or fixed with theta_rad")
    if not np.isfinite(theta) or abs(np.sin(theta)) < 1e-10:
        raise ValueError("theta is nonfinite or has vanishing measurement coupling")
    for mode in modes:
        wm, xi, nth = [mode[k] for k in ("omega_m", "xi", "nth")]
        c = np.sqrt(wm*xi)*np.sin(theta)
        ell = np.sqrt(wm*xi)*np.cos(theta)
        fth, frad = 2*physics.Gamma*(2*nth+1), wm*xi
        lam, big_lam = c*c, c*ell
        wt = np.sqrt(wm*np.sqrt(wm*(wm+2*big_lam)+(fth+frad)*lam))
        gt = np.sqrt(physics.Gamma**2-2*wm*(wm+big_lam)+2*wt**2)
        vq = (gt-physics.Gamma)/lam
        vp = vq*((wt/wm)**2-physics.Gamma*(gt-physics.Gamma)/(2*wm**2))
        vqp = vq*vq*lam/(2*wm)
        v = np.array([[vq, vqp], [vqp, vp]])
        mode.update(theta=theta, c_theta=c, L_theta=ell, M=1., fth=fth, frad=frad,
                    nbar=fth+frad, lambda_theta=lam, Lambda_theta=big_lam,
                    omega_theta=wt, gamma_theta=gt, V_cond=v,
                    K_forward=v@np.array([c, 0.])+np.array([0., ell]))
        if not np.all(np.isfinite(v)) or min(vq, vp) <= 0:
            raise ValueError(f"Invalid conditional covariance for {label}")
    return modes


def causal_filters(omega, mode, physics):
    w = np.asarray(omega, dtype=float)
    wm, wt, gt, c = [mode[k] for k in ("omega_m", "omega_theta", "gamma_theta", "c_theta")]
    wf, gf, gamma = physics.omega_fb, physics.g_fb, physics.Gamma
    denom = c*(wf-1j*w)*(wt**2-1j*gt*w-w*w)
    hq = (wf*(wt**2-wm**2)-1j*w*((gt-gamma)*wf+wt**2-wm**2-gf*wf*wm)
          -w*w*(gt-gamma))/denom
    hp = (-(gt-gamma)*wf*wm**2
          -1j*w*((wt**2-wm**2-(gt-gamma)*gamma)*wf-wm*(gt-gamma)*(gf*wf+wm))
          -w*w*(wt**2-wm**2-(gt-gamma)*gamma-gf*wf*wm))/(wm*denom)
    return hq, hp


def kernels(omega, mode, physics):
    hq, hp = causal_filters(omega, mode, physics)
    mbq, mbp = (hq-hq.conj())/np.sqrt(2), (hp+hp.conj())/np.sqrt(2)
    return np.array([abs(mbq)**2, abs(mbp)**2, -np.real(hq*hp.conj())])


def measurement_psd(omega, mode, physics):
    w = np.asarray(omega, dtype=float)
    wm, c, ell, nbar = [mode[k] for k in ("omega_m", "c_theta", "L_theta", "nbar")]
    gf, wf = physics.g_fb, physics.omega_fb
    g = -1j*w*gf*wf/(wf-1j*w)
    f = wm**2-1j*physics.Gamma*w-w*w
    ag2 = gf**2*wf**2*w*w/(wf**2+w*w)
    # Keep the legacy algebra for reproducibility at sharply resonant bins.
    denominator = (wm**2-w*w)**2+(physics.Gamma*w)**2+wm*(g*f.conj()+g.conj()*f)+wm**2*ag2
    numerator = nbar+ag2/(c*c)-2*gf*wf*w*w*ell/(c*(w*w+wf*wf))
    sqq = wm**2/denominator*numerator
    response = 1/(f+wm*g)
    return np.real(c*c*sqq+1+c*wm*(response*(ell-g/c)+response.conj()*(ell-g.conj()/c)))


def integration_grid(mode, physics, dt):
    cap = max(8*np.pi/dt, 4*mode["omega_m"], 4*mode["omega_theta"], 4*physics.omega_fb)
    low = max(1e-9, .2*min(mode["omega_m"], mode["omega_theta"], physics.omega_fb))
    grids = [np.array([0.]), np.geomspace(1e-10, cap, 120000), np.linspace(1e-10, low, 20000)]
    for center, specs in [(mode["omega_m"], [(.30,30000),(.10,30000),(.03,30000),(.01,20000)]),
                          (mode["omega_theta"], [(.30,30000),(.10,30000),(.03,30000),(.01,20000)]),
                          (physics.omega_fb, [(.30,20000),(.10,20000),(.03,15000)])]:
        grids.extend(np.linspace(max(1e-10, center*(1-frac)), center*(1+frac), n) for frac,n in specs)
    return np.unique(np.concatenate(grids))


def integrate(omega, values):
    # Same extended-precision trapezoid convention as sim39/sim44.
    w = np.asarray(omega, dtype=np.longdouble)
    y = np.asarray(values, dtype=np.longdouble)
    return np.asarray(np.sum((y[..., 1:]+y[..., :-1])*np.diff(w)/2, axis=-1), dtype=float)


def continuous_reconstruction(mode, physics, dt):
    w = integration_grid(mode, physics, dt)
    return integrate(w, kernels(w, mode, physics)*measurement_psd(w, mode, physics))/np.pi


def causal_triplet(mode):
    v = mode["V_cond"]
    return np.array([v[0,0], v[1,1], v[0,1]])


def covariance(values, modes, physics):
    plus, minus = values
    a, b = [p["omega_m"] for p in modes]
    transform = np.array([[np.sqrt(physics.Omega/a),0,np.sqrt(physics.Omega/b),0],
                          [0,np.sqrt(a/physics.Omega),0,np.sqrt(b/physics.Omega)],
                          [np.sqrt(physics.Omega/a),0,-np.sqrt(physics.Omega/b),0],
                          [0,np.sqrt(a/physics.Omega),0,-np.sqrt(b/physics.Omega)]])/np.sqrt(2)
    normal = np.array([[plus[0],plus[2],0,0],[plus[2],plus[1],0,0],
                       [0,0,minus[0],minus[2]],[0,0,minus[2],minus[1]]])
    return transform@normal@transform.T


def covariance_metrics(values, modes, physics):
    """Physicality, logarithmic negativity, and the witness beta = Sigma - det(V)."""
    v = covariance(values, modes, physics)
    dets = [q*p-c*c for q,p,c in values]
    mode_ok = [bool(np.all(np.isfinite(t)) and t[0]>0 and t[1]>0 and d>=1-1e-10)
               for t,d in zip(values,dets)]
    if not np.all(np.isfinite(v)):
        return dict(physical=False, EN_physical=np.nan, EN_raw=np.nan,
                    Sigma=np.nan, DetV=np.nan, beta=np.nan, uncertainty_min_eigenvalue=np.nan,
                    common_det=float(dets[0]), difference_det=float(dets[1]))
    j = np.kron(np.eye(2), np.array([[0.,1.],[-1.,0.]]))
    minimum = float(np.linalg.eigvalsh(v+1j*j)[0])
    physical = all(mode_ok) and minimum>=-1e-10
    sigma = np.linalg.det(v[:2,:2])+np.linalg.det(v[2:,2:])-2*np.linalg.det(v[:2,2:])
    detv = np.linalg.det(v)
    nu2 = .5*(sigma-np.sqrt(max(0.,sigma*sigma-4*detv)))
    raw = float(-.5*np.log2(nu2)) if nu2>0 else np.nan
    return dict(physical=bool(physical),
                EN_physical=max(0.,raw) if physical and np.isfinite(raw) else np.nan,
                EN_raw=raw, Sigma=float(sigma), DetV=float(detv), beta=float(sigma-detv),
                uncertainty_min_eigenvalue=minimum, common_det=float(dets[0]), difference_det=float(dets[1]))


def metrics(values, modes, physics):
    """Preserve the zero-threshold beta convention used by archived research runs."""
    result = covariance_metrics(values, modes, physics)
    result["beta"] -= 1
    result["detected"] = bool(result["physical"] and result["beta"] > 1e-10)
    return result
