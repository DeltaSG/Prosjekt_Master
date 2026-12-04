
"""Empirical stability limit of IFRK4 for KdV travelling waves, compared with the
frozen-coefficient estimate  dt <= 2*sqrt(2) / (k_max * max|u|).

Test 1: amplitudes 7, 9, 11 at the notebook's N.
Test 2: amplitude 9 for several N, to see how the limit scales with resolution:
        dt_max ~ N^-1  -> advective limit (k_max |u|)
        dt_max ~ N^-2 or N^-3 -> dispersion still enters through the integrating factor

Run in the notebook after P, N and mean are defined, or set them below.
"""
import numpy as np
from camera.camera_file import Camera
from camera.tools import make_wave, MODELS

# P, N, mean = ...          # uncomment if not already defined in the notebook
AMPS = (7, 9, 11)
N_SCAN = (128, 256, 512)    # grids for test 2; N=64 cannot resolve a=9 (reach 46 > 32)
AMP_SCAN = 9
N_STEPS = 2000              # a run counts as stable if it survives this many steps
P = 2 * np.pi
mean = 0.0
N = 2**7


def is_stable(wave, dt, n_grid, n_steps=N_STEPS, method="ifrk4"):
    """True if the solver runs n_steps steps without blowing up."""
    _, Solver = MODELS[wave.model]
    s = Solver(camera=Camera(P, n_grid, dt), T=n_steps * dt, u0=wave.phi, save_every=n_steps)
    with np.errstate(all="ignore"):
        try:
            _, u = getattr(s, method)()
        except (FloatingPointError, OverflowError, ValueError):
            return False
    u_end = np.asarray(u)[-1].real
    return bool(np.all(np.isfinite(u_end)) and np.abs(u_end).max() < 2 * np.abs(wave.phi).max())


def dt_limit(wave, n_grid, lo, hi, iters=12, **kw):
    """Largest stable dt in [lo, hi], by bisection on a log scale."""
    if not is_stable(wave, lo, n_grid, **kw):
        raise RuntimeError(f"unstable already at dt={lo:.2e}; lower the bracket")
    if is_stable(wave, hi, n_grid, **kw):
        print(f"  still stable at dt={hi:.2e}; raise the bracket")
        return hi
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if is_stable(wave, mid, n_grid, **kw) else (lo, mid)
    return lo


def measure(amp, n_grid):
    """Newton wave on an n_grid grid, its estimate and its observed dt limit."""
    w = make_wave("kdv", P, amp, mean, Camera(P, n_grid, 1e-3), n_steps=100)
    kmax = np.pi * n_grid / P
    umax = np.abs(w.phi).max()
    est = 2 * np.sqrt(2) / (kmax * umax)
    obs = dt_limit(w, n_grid, est / 16, est * 16)
    return {"amp": amp, "N": n_grid, "umax": umax, "reach": w.spectral_reach(),
            "estimate": est, "observed": obs, "ratio": obs / est}


def report(r):
    print(f"a={r['amp']:>3}  N={r['N']:>4}  max|u|={r['umax']:7.3f}  "
          f"reach={r['reach']:>4}/{r['N']//2:<4}  estimate={r['estimate']:.2e}  "
          f"observed={r['observed']:.2e}  observed/estimate={r['ratio']:.2f}")


if __name__ == "__main__" or "P" in globals():
    print("Test 1: amplitude dependence")
    amp_results = [measure(a, N) for a in AMPS]
    for r in amp_results:
        report(r)

    print(f"\nTest 2: resolution dependence, a={AMP_SCAN}")
    n_results = [measure(AMP_SCAN, n) for n in N_SCAN]
    for r in n_results:
        report(r)

    Ns = np.array([r["N"] for r in n_results], dtype=float)
    obs = np.array([r["observed"] for r in n_results])
    slope = np.polyfit(np.log(Ns), np.log(obs), 1)[0]
    print(f"\ndt_max ~ N^{slope:.2f}   (-1: advective limit;  -2 or -3: dispersion enters)")