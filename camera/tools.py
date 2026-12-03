import numpy as np
import numpy.fft as nf  
from dataclasses import dataclass, asdict
from scipy.special import ellipk
from camera.spectralCamera import *
from camera.pdeCamera import *
from camera.help import *
from waves.soliton import kdv_cnoidal

MODELS = {"kdv": (KdVNewton, KdV), "whitham": (WhithamNewton, Whitham)}

def symbols(model,k):
    if model == "kdv":
        return kdVDispersion(k)
    elif model == "whitham":
        return whithamDispersion(np.asarray(k, dtype=float))
    raise ValueError(f"Unknown model {model}, must be one of {list(MODELS.keys())}")
    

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
    nps = pos_half(n,o)

    ltp = lt(kp)
    ntp = nt(kp)

    ell_abs = abs_diff(ellp,ltp)
    ell_rel = rel_diff(ellp,ltp)

    n_abs = abs_diff(nps,ntp)
    n_rel = rel_diff(nps,ntp)

    return kp,[ellp, ell_abs, ell_rel], [nps,n_abs, n_rel]

### Travelling wave class

@dataclass
class TravellingWave:
    model: str                    # "kdv", "whitham" or "fkdv"
    P: float
    amp: float
    mean: float
    x: np.ndarray                 # grid of one period, x = dx * arange(N)
    k: np.ndarray                 # rfft wavenumbers, 0..N/2
    phi_hat: np.ndarray           # Newton coefficients (rfft, forward-normalised)
    phi: np.ndarray               # Newton profile on x
    c: float
    B: float
    newton_residual: float
    alpha: float | None = None    # fKdV exponent
    phi_cnoidal: np.ndarray | None = None   # KdV only
    c_cnoidal: float | None = None
    m: float | None = None        # elliptic parameter
    q: float | None = None        # nome, sets the spectral decay

    @property
    def N(self):
        return self.x.size

    @property
    def crest(self):
        return float(self.phi[0])

    @property
    def crest_ratio(self):
        """phi(0)/c. For Whitham the branch of periodic waves ends at the
        highest wave, phi(0) = c, so values near 1 mean close to the cusp."""
        return self.crest / self.c

    @property
    def profile_error(self):
        if self.phi_cnoidal is None:
            return None
        return float(np.abs(self.phi - self.phi_cnoidal).max())

    def symbol(self, k=None):
        """True l(k) of this wave's model, on k (default: its own rfft grid)."""
        return symbols(self.model, self.k if k is None else k)

    def spectral_reach(self, tol=1e-12):
        """Last mode with |phi_hat_j| > tol * max|phi_hat| (j >= 1)."""
        a = np.abs(self.phi_hat)
        above = np.flatnonzero(a[1:] > tol * a.max()) + 1
        return int(above.max()) if above.size else 0

    def summary(self):
        """Scalar fields and diagnostics, one DataFrame row."""
        row = {k: v for k, v in asdict(self).items() if np.ndim(v) == 0}
        return row | {"N": self.N, "crest_ratio": self.crest_ratio,
                      "spectral_reach": self.spectral_reach(), "profile_error": self.profile_error}


WavePair = TravellingWave          # old name, still works


def make_wave(model, P, amp, mean, camera, alpha=None, n_steps=50):
    """Solve for one travelling wave with the Newton solver of `model`."""
    Newton, _ = MODELS[model]
    kw = {"alpha": alpha} if model == "fkdv" else {}
    w = Newton(P=P, target_amp=amp, mean=mean, camera=camera, **kw)
    w.solve_w_continuation(n_steps=n_steps)
    phi = w.get_physical(w.phi_hat)
    x = camera.dx * np.arange(w.N)
    res = float(np.linalg.norm(w.residual(w.u, amp)))
    wave = TravellingWave(model, P, amp, mean, x, w.k.copy(), w.phi_hat.copy(), phi,
                          float(w.c), float(w.B), res, alpha)
    if model == "kdv":
        phi_cn, c_cn, m = kdv_cnoidal(P, phi[0], mean, x, np.array([0.0]))
        wave.phi_cnoidal, wave.c_cnoidal, wave.m = phi_cn[0], float(c_cn), float(m)
        wave.q = float(np.exp(-np.pi * ellipk(1 - m) / ellipk(m)))
    return wave


def make_pair(P, amp, mean, camera, n_steps=50):
    """KdV wave with its cnoidal counterpart (kept for older notebooks)."""
    return make_wave("kdv", P, amp, mean, camera, n_steps=n_steps)


def make_waves(model, amps, P, mean, camera, alpha=None, n_steps=50, skip_failed=True):
    """One wave per amplitude. Waves whose Newton iteration fails (e.g. beyond
    the highest Whitham wave) are skipped with a message, or raise if
    skip_failed is False."""
    waves = []
    for a in amps:
        try:
            waves.append(make_wave(model, P, float(a), mean, camera, alpha, n_steps))
        except RuntimeError as err:
            if not skip_failed:
                raise
            print(f"{model}: no convergence for amp={a:g} ({err})")
    return waves


# ------------------------------------------------------------ one evolution
@dataclass
class Evolution:
    wave: TravellingWave
    t: np.ndarray                 # (n_t,)
    dt: float                     # solver step
    save_every: int
    u_solver: np.ndarray          # (n_t, N)
    u_rotation: np.ndarray        # (n_t, N)
    u_cnoidal: np.ndarray | None = None   # KdV only

    @property
    def pair(self):               # old name
        return self.wave

    @property
    def h(self):
        """Time between stored frames."""
        return self.dt * self.save_every

    def spectra(self, which="solver"):
        """Forward-normalised rfft of the frames, shape (n_t, N//2+1)."""
        u = getattr(self, f"u_{which}")
        if u is None:
            raise ValueError(f"no {which} evolution for model {self.wave.model!r}")
        return nf.rfft(u, axis=1, norm="forward")

    def error(self, which="solver", ref="rotation"):
        """max_x |u_which - u_ref| at every stored time."""
        return np.abs(getattr(self, f"u_{which}") - getattr(self, f"u_{ref}")).max(axis=1)

    def mode_error(self, which="solver", ref="rotation"):
        """Relative error per mode and time, |U - U_ref| / |U_ref|, shape (n_t, N//2+1)."""
        U, R = self.spectra(which), self.spectra(ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.abs(U - R) / np.abs(R)


def rotation(wave, t):
    """Exact travelling wave: rotate each Fourier mode, phi_hat_j e^{-i k_j c t}."""
    dx = wave.x[1] - wave.x[0]
    k = 2 * np.pi * nf.rfftfreq(wave.N, d=dx)            # same length as phi_hat
    if wave.model == "kdv" and wave.c_cnoidal is not None:
        c = wave.c_cnoidal
    else:
        c = wave.c
    U = wave.phi_hat[None, :] * np.exp(-1j * k[None, :] * c * t[:, None])
    return nf.irfft(U, n=wave.N, axis=1, norm="forward")


def make_evolution(wave, camera, T, save_every=1, method="ifrk4"):
    _, Solver = MODELS[wave.model]
    kw = {"alpha": wave.alpha} if wave.model == "fkdv" else {}
    s = Solver(camera=camera, T=T, u0=wave.phi, save_every=save_every, **kw)
    t, u = getattr(s, method)()
    t = np.asarray(t)
    u_cn = None
    if wave.model == "kdv":
        u_cn, _, _ = kdv_cnoidal(wave.P, wave.phi[0], wave.mean, wave.x, t)
    return Evolution(wave, t, camera.dt, save_every, np.asarray(u).real, rotation(wave, t), u_cn)

# ## Diff mellom kdv of cnoidal
# @dataclass
# class WavePair:
#     P:      float
#     amp:    float
#     mean:   float
#     x:      np.ndarray
#     k:      np.ndarray
#     phi_hat:np.ndarray
#     phi:    np.ndarray
#     c:      float
#     B:      float
#     newton_res:float
#     phi_cnoidal:np.ndarray | None = None
#     c_cnoidal:float | None = None
#     m: float | None = None
#     q: float | None = None

#     @property
#     def N(self):
#         return self.x.size

#     @property
#     def profile_error(self):
#         return None if self.phi_cnoidal is None else np.abs(self.phi - self.phi_cnoidal).max()
    
#     def summary(self):
#         """Scalar fields for a DataFrame row"""
#         return {k:v for k, v in asdict(self).items() if np.ndim(v) == 0} | {"profile_error": self.profile_error}


# def make_pair(P,amp,mean,camera):
#     w = KdVNewton(P=P,target_amp=amp,mean=mean,camera=camera)
#     w.solve_w_continuation()
#     phi = w.get_physical(w.phi_hat_mid)
#     x = camera.x 
#     k = w.k
#     res = np.linalg.norm(w.residual(w.u, amp))

#     phi_cn, c_cn, m = kdv_cnoidal(P=P,crest = amp, mean=mean, x=x, t=0)
#     q = np.exp(-np.pi* ellipk(1-m)/ellipk(m))

#     return WavePair(P,amp,mean,x,k,w.phi_hat_mid.copy(), phi, w.c,w.B,res,phi_cn[0], c_cn, m,q)


# ## Time evolution differenceses

# @dataclass
# class Evolution:
#     pair: WavePair
#     t: np.ndarray                 # (n_t,)
#     dt: float                     # solver step
#     save_every: int
#     u_solver: np.ndarray          # (n_t, N)
#     u_rotation: np.ndarray        # (n_t, N)
#     u_cnoidal: np.ndarray | None = None

#     @property
#     def h(self):
#         """Time between stored frames."""
#         return self.dt * self.save_every

#     def spectra(self, which="solver"):
#         """Forward-normalised rfft of the frames, shape (n_t, N//2+1)."""
#         u = getattr(self, f"u_{which}")
#         return nf.rfft(u, axis=1, norm="forward")

#     def error(self, which="solver", ref="rotation"):
#         """max_x |u_which - u_ref| at every stored time."""
#         return np.abs(getattr(self, f"u_{which}") - getattr(self, f"u_{ref}")).max(axis=1)

#     def mode_error(self, which="solver", ref="rotation"):
#         """Relative error per mode and time, |U - U_ref| / |U_ref|, shape (n_t, N//2+1)."""
#         U, R = self.spectra(which), self.spectra(ref)
#         with np.errstate(divide="ignore", invalid="ignore"):
#             return np.abs(U - R) / np.abs(R)


# def rotation(pair, t):
#     """Exact travelling wave: rotate each Fourier mode, phi_hat_j e^{-i k_j c t}."""
#     U = pair.phi_hat[None, :] * np.exp(-1j * pair.k[None, :] * pair.c * t[:, None])
#     return nf.irfft(U, n=pair.N, axis=1, norm="forward")


# def make_evolution(pair, camera, T, save_every=1, method="ifrk4"):
#     s = KdV(camera=camera, T=T, u0=pair.phi, save_every=save_every)
#     t, u = getattr(s, method)()
#     t = np.asarray(t)
#     u_cn = None
#     if pair.c_cnoidal is not None:
#         u_cn, _, _ = kdv_cnoidal(pair.P, pair.amp, pair.mean, pair.x, t)
#     return Evolution(pair, t, camera.dt, save_every, np.asarray(u).real,
#                      rotation(pair, t), u_cn)

