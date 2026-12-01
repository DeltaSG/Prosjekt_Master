import numpy as np
import numpy.fft as nf  
from dataclasses import dataclass, asdict
from scipy.special import ellipk
from camera.spectralCamera import KdVNewton
from camera.pdeCamera import KdV
from waves.soliton import kdv_cnoidal

def order(k):
    ordered = np.argsort(k)
    ko = k[ordered]
    return ordered, ko

def pos_half(arr, order):
    N = len(order)
    return arr[order][N//2:]

def abs_diff(arr, comp):
    return np.abs(arr - comp)

def rel_diff(arr,comp):
    return np.abs(abs_diff(arr,comp)/comp)

# Vidre: 
# lage funksjon som tar inn ell og nu og teoretiske verdier, og k, og gir ut alt over

def diff(k,ell, n, lt , nt):
    """Returns:kp,[ellp, ell_abs, ell_rel], [np,n_abs, n_rel]"""
    o, ko = order(k)
    kp = pos_half(ko,o)
    ellp = pos_half(ell,o)
    np = pos_half(n,o)

    ltp = lt(kp)
    ntp = nt(kp)

    ell_abs = abs_diff(ellp,ltp)
    ell_rel = rel_diff(ellp,ltp)

    n_abs = abs_diff(np,ntp)
    n_rel = rel_diff(np,ntp)

    return kp,[ellp, ell_abs, ell_rel], [np,n_abs, n_rel]

## Diff mellom kdv of cnoidal
@dataclass
class WavePair:
    P:      float
    amp:    float
    mean:   float
    x:      np.ndarray
    k:      np.ndarray
    phi_hat:np.ndarray
    phi:    np.ndarray
    c:      float
    B:      float
    newton_res:float
    phi_cnoidal:np.ndarray | None = None
    c_cnoidal:float | None = None
    m: float | None = None
    q: float | None = None

    @property
    def N(self):
        return self.x.size

    @property
    def profile_error(self):
        return None if self.phi_cnoidal is None else np.abs(self.phi - self.phi_cnoidal).max()
    
    def summary(self):
        """Scalar fields for a DataFrame row"""
        return {k:v for k, v in asdict(self).items() if np.ndim(v) == 0} | {"profile_error": self.profile_error}


def make_pair(P,amp,mean,camera):
    w = KdVNewton(P=P,target_amp=amp,mean=mean,camera=camera)
    w.solve_w_continuation()
    phi = w.get_physical(w.phi_hat_mid)
    x = camera.x 
    k = w.k
    res = np.linalg.norm(w.residual(w.u, amp))

    phi_cn, c_cn, m = kdv_cnoidal(P=P,crest = amp, mean=mean, x=x, t=0)
    q = np.exp(-np.pi* ellipk(1-m)/ellipk(m))

    return WavePair(P,amp,mean,x,k,w.phi_hat_mid.copy(), phi, w.c,w.B,res,phi_cn[0], c_cn, m,q)


## Time evolution differenceses

# ------------------------------------------------------------ one evolution
@dataclass
class Evolution:
    pair: WavePair
    t: np.ndarray                 # (n_t,)
    dt: float                     # solver step
    save_every: int
    u_solver: np.ndarray          # (n_t, N)
    u_rotation: np.ndarray        # (n_t, N)
    u_cnoidal: np.ndarray | None = None

    @property
    def h(self):
        """Time between stored frames."""
        return self.dt * self.save_every

    def spectra(self, which="solver"):
        """Forward-normalised rfft of the frames, shape (n_t, N//2+1)."""
        u = getattr(self, f"u_{which}")
        return nf.rfft(u, axis=1, norm="forward")

    def error(self, which="solver", ref="rotation"):
        """max_x |u_which - u_ref| at every stored time."""
        return np.abs(getattr(self, f"u_{which}") - getattr(self, f"u_{ref}")).max(axis=1)

    def mode_error(self, which="solver", ref="rotation"):
        """Relative error per mode and time, |U - U_ref| / |U_ref|, shape (n_t, N//2+1)."""
        U, R = self.spectra(which), self.spectra(ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.abs(U - R) / np.abs(R)


def rotation(pair, t):
    """Exact travelling wave: rotate each Fourier mode, phi_hat_j e^{-i k_j c t}."""
    U = pair.phi_hat[None, :] * np.exp(-1j * pair.k[None, :] * pair.c * t[:, None])
    return nf.irfft(U, n=pair.N, axis=1, norm="forward")


def make_evolution(pair, camera, T, save_every=1, method="ifrk4"):
    s = KdV(camera=camera, T=T, u0=pair.phi, save_every=save_every)
    t, u = getattr(s, method)()
    t = np.asarray(t)
    u_cn = None
    if pair.c_cnoidal is not None:
        u_cn, _, _ = kdv_cnoidal(pair.P, pair.amp, pair.mean, pair.x, t)
    return Evolution(pair, t, camera.dt, save_every, np.asarray(u).real,
                     rotation(pair, t), u_cn)

