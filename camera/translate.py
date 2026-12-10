"""Exact time evolution of a travelling wave by rotation of its Fourier modes.

A travelling wave u(x, t) = phi(x - c t) satisfies, mode by mode,

    u_hat_k(t) = phi_hat_k * exp(-i k c t),

so each Fourier coefficient only rotates in the complex plane with angular
frequency k c. No time integration takes place: every saved frame is computed
directly from the initial profile at t_n = n * dt, so there is no accumulated
error and the only error is round-off (~1e-15).

Output follows the same format as Solver.ifrk4() in pdeCamera.py:
    t : (n_t,)    saved times
    u : (n_t, N)  physical profiles, one row per saved time
so the two can be compared directly or passed to the LSM in the same way.

physical_rotation does the same with np.roll in physical space. It is exact
only when c*dt/dx is an integer (whole grid points per step); otherwise the
shift is rounded and a warning is raised.
"""
import numpy as np
import numpy.fft as nf


def exact_rotation(u0, c, dt, T, L=2 * np.pi, camera=None, save_every=1,
                   return_hat=False):
    """Evolve the profile u0 as a travelling wave with speed c up to time T.

    Parameters
    ----------
    u0         : (N,) real array, wave profile on a uniform periodic grid.
    c          : wave speed (positive c moves the wave to the right).
    dt         : time step between frames.
    T          : final time. The number of steps is round(T/dt), as in ifrk4.
    L          : length of the periodic domain (ignored if camera is given).
    camera     : optional Camera object; if given, dx is taken from camera.dx.
    save_every : keep every save_every-th step (t = 0 is always kept).
    return_hat : if True, also return the Fourier coefficients (n_t, N).

    Returns
    -------
    t, u            (and u_hat if return_hat=True)
    """
    u0 = np.asarray(u0, dtype=float)
    N = u0.size
    dx = camera.dx if camera is not None else L / N

    k = 2 * np.pi * nf.fftfreq(N, d=dx)     # same k as Camera / Solver
    u0_hat = nf.fft(u0)

    n_steps = int(round(T / dt))
    steps = np.arange(0, n_steps + 1, save_every)
    t = steps * dt                          # computed from integers: no drift

    # Rotation of every mode at every saved time: shape (n_t, N)
    u_hat = u0_hat[None, :] * np.exp(-1j * c * np.outer(t, k))

    # For even N the Nyquist mode cannot be shifted exactly on the grid;
    # .real keeps the same convention as the PDE solvers (and the Newton
    # profiles have a zero Nyquist coefficient, so nothing is lost there).
    u = nf.ifft(u_hat, axis=1).real

    if return_hat:
        return t, u, u_hat
    return t, u


def physical_rotation(u0, c, dt, T, L=2 * np.pi, camera=None, save_every=1,
                      tol=1e-9):
    """Evolve u0 as a travelling wave by shifting grid values with np.roll.

    Same inputs and output format as exact_rotation. np.roll can only move
    the profile by a whole number of grid points, so the result is exact
    only when c*dt/dx is an integer. Otherwise every frame is shifted by
    round(c*t/dx) points and a warning is issued; the position error is then
    at most dx/2 at each frame (it does not accumulate, since the shift is
    computed from t directly).

    Returns
    -------
    t, u, shifts   where shifts[n] is the number of grid points frame n was
                   moved (useful for checking the rounding).
    """
    import warnings

    u0 = np.asarray(u0, dtype=float)
    N = u0.size
    dx = camera.dx if camera is not None else L / N

    s = c * dt / dx                         # grid points moved per step
    if abs(s - round(s)) > tol:
        warnings.warn(
            f"c*dt/dx = {s:.6g} is not an integer: shifts are rounded to the "
            f"nearest grid point (position error up to dx/2 = {dx/2:.3g}). "
            f"Choose dt = m*dx/c for an exact roll.", stacklevel=2)

    n_steps = int(round(T / dt))
    steps = np.arange(0, n_steps + 1, save_every)
    t = steps * dt
    shifts = np.rint(c * t / dx).astype(int)

    u = np.array([np.roll(u0, sh) for sh in shifts])
    return t, u, shifts


class ExactTravelling:
    """Drop-in replacement for a pdeCamera Solver: same constructor style and
    the same ifrk4()/splitStep() methods, but the evolution is the exact
    Fourier rotation. Lets WavePacket.mainloop() use it unchanged."""

    def __init__(self, camera, T, u0, c, save_every=1):
        self.camera, self.T, self.c = camera, T, c
        self.u0 = np.asarray(u0, dtype=float)
        self.save_every = save_every

    def ifrk4(self):
        self.t, self.u = exact_rotation(self.u0, self.c, self.camera.dt,
                                        self.T, camera=self.camera,
                                        save_every=self.save_every)
        return self.t, self.u

    splitStep = ifrk4          # same result whichever method is called


if __name__ == "__main__":
    # Check against a smooth periodic profile whose translation is known in
    # closed form: phi(x) = exp(cos x) on [-pi, pi).
    N, L = 64, 2 * np.pi
    x = np.linspace(-L / 2, L / 2, N, endpoint=False)
    c, dt, T = 1.3, 5e-3, 10.0

    t, u = exact_rotation(np.exp(np.cos(x)), c, dt, T, L=L)
    u_true = np.exp(np.cos(x[None, :] - c * t[:, None]))
    print(f"frames: {u.shape[0]}, final time: {t[-1]}")
    print(f"max error vs exp(cos(x - ct)): {np.max(np.abs(u - u_true)):.2e}")

    # Fourier rotation vs physical roll when c*dt is a whole number of
    # grid points (here 3 points per step): the two must agree exactly.
    dx = L / N
    c_int = 3 * dx / dt
    t, u_four = exact_rotation(np.exp(np.cos(x)), c_int, dt, T, L=L)
    _, u_roll, _ = physical_rotation(np.exp(np.cos(x)), c_int, dt, T, L=L)
    print(f"max |Fourier - roll| (integer shift): "
          f"{np.max(np.abs(u_four - u_roll)):.2e}")