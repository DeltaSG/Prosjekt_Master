"""Theory for the per-mode least-squares problem, as functions of the data.

Every function takes the data as it exists in the notebooks:

    H       : list (or array) of J solutions, each of shape (frames, N), in physical space
    c_list  : the J wave speeds (only needed for travelling-wave data / exact derivative)
    camera  : the Camera object (uses camera.N, camera.k, camera.dt)
    ell_true, nu_true : callables k -> true symbol, e.g. kdVDispersion and lambda k: 0.5 + 0*k

The model is  u_t + (L u)_x + nu (u^2)_x = 0,  so at each mode k_q (k = k_q)

    (A_q)_{s,1} = -ik u_hat,   (A_q)_{s,2} = -ik (u^2)_hat,   (b_q)_s = d/dt u_hat,
    X_q = (ell_q, nu_q),       estimate  X_bar_q = A_q^+ b_q,  error  dX_q = X_bar_q - X_q.

Arrays are indexed by mode first. Unless stated otherwise only the positive modes
q = 1, ..., N/2 - 1 are returned (k = 0 carries no information, Nyquist is zeroed by dealiasing).

All transforms use one FFT convention, `norm` (default "forward", as in the notebooks).
The results do not depend on the convention, but a_1, a_2 and b must share it.

References: Lemma/Theorem numbers refer to claude/lsq_cond_proof.tex (general bound) and
claude/lsq_error_bounds.tex (travelling-wave formulas).

Typical use
-----------
    from lsq_theory import *
    nu_true = lambda k: 0.5 * np.ones_like(k)
    df = analyse(H, c_list, c1, kdVDispersion, nu_true)          # one table with everything
    df.query("k <= 7")
"""
import numpy as np
import pandas as pd

EPS = np.finfo(float).eps


# ----------------------------------------------------------------------------------------------
# 0. Fourier data
# ----------------------------------------------------------------------------------------------
def positive_modes(camera):
    """Indices q = 1, ..., N/2 - 1 and the wavenumbers k_q."""
    q = np.arange(1, camera.N // 2)
    return q, camera.k[q]


def fourier(u, norm="forward"):
    """u_hat of one solution, shape (frames, N)."""
    return np.fft.fft(np.asarray(u, dtype=float), axis=-1, norm=norm)


def square_hat(u, norm="forward"):
    """(u^2)_hat with the 3/2 rule, in the same convention as fourier(u, norm).

    Self-contained, so it cannot disagree with fourier() about the normalisation
    (the bug where the u^2 column came out N times too large).
    """
    u = np.asarray(u, dtype=float)
    N = u.shape[-1]
    Np, h = 3 * N // 2, N // 2
    c = np.fft.fft(u, axis=-1, norm="forward")                    # Fourier coefficients
    pad = np.zeros(u.shape[:-1] + (Np,), dtype=complex)
    pad[..., :h] = c[..., :h]
    pad[..., -(h - 1):] = c[..., -(h - 1):]
    u_fine = np.fft.ifft(pad, axis=-1, norm="forward").real       # u on the 3N/2 grid
    sq = np.fft.fft(u_fine**2, axis=-1, norm="forward")
    out = np.zeros(u.shape[:-1] + (N,), dtype=complex)
    out[..., :h] = sq[..., :h]
    out[..., -(h - 1):] = sq[..., -(h - 1):]
    return out if norm == "forward" else out * (N if norm == "backward" else np.sqrt(N))


def ddt_stencil(u_hat, dt):
    """Fourth-order central difference in time; drops two frames at each end."""
    return (-u_hat[4:] + 8 * (u_hat[3:-1] - u_hat[1:-3]) + u_hat[:-4]) / (12 * dt)


def measured_speed(u, camera, stride=1, n_modes=4, tol=1e-10, norm="forward"):
    """Numerical propagation speed of one solution (frames, N), from the frames themselves.

    For a travelling wave u_hat(k, t) = phi_hat(k) e^{-ik c t}, so the phase of each mode turns
    at rate -k c. For each of the n_modes lowest modes whose amplitude exceeds tol * max|u_hat|,
    fit the unwrapped phase against t (frame spacing camera.dt * stride) by least squares, and
    average the speeds weighted by |u_hat|^2. Returns c (float).
    """
    uh = fourier(u, norm)
    t = np.arange(uh.shape[0]) * camera.dt * stride
    amp = np.abs(uh[0])
    q_all = np.arange(1, camera.N // 2)
    q = q_all[amp[q_all] > tol * amp.max()][:n_modes]
    if q.size == 0:
        raise ValueError("no mode above tol: cannot measure the speed")
    speeds, weights = [], []
    for qq in q:
        phase = np.unwrap(np.angle(uh[:, qq]))
        slope = np.polyfit(t, phase, 1)[0]
        speeds.append(-slope / camera.k[qq])
        weights.append(amp[qq]**2)
    return float(np.average(speeds, weights=weights))


def measured_speeds(H, camera, stride=1, **kw):
    """measured_speed for every solution in H. Shape (J,)."""
    return np.array([measured_speed(u, camera, stride, **kw) for u in H])


def resolve_speeds(H, camera, c_list=None, speeds="given", stride=1):
    """The speeds to use: c_list as given, or measured from the frames (speeds="measured")."""
    if speeds == "measured":
        return measured_speeds(H, camera, stride)
    if speeds == "given":
        if c_list is None:
            raise ValueError("speeds='given' needs c_list; use speeds='measured' otherwise")
        return np.asarray(c_list, dtype=float)
    raise ValueError("speeds must be 'given' or 'measured'")


# ----------------------------------------------------------------------------------------------
# 1. The least-squares system
# ----------------------------------------------------------------------------------------------
def build_system(H, camera, c_list=None, derivative="travelling", stride=1, norm="forward",
                 modes=None, speeds="given"):
    """Assemble A_q and b_q for every mode.

    derivative = "travelling": b = -ik c_j u_hat (exact time derivative of a travelling wave).
                               All frames are used. The speeds c_j are c_list (speeds="given")
                               or the propagation speed measured from the frames
                               (speeds="measured", see measured_speed).
    derivative = "fd"        : b = fourth-order stencil in time with step camera.dt * stride;
                               A uses the same frames (two dropped at each end).

    Returns
    -------
    A : (modes, samples, 2)   columns a_1 = -ik u_hat, a_2 = -ik (u^2)_hat
    b : (modes, samples)
    k : (modes,)
    """
    q, k = positive_modes(camera) if modes is None else (modes, camera.k[modes])
    if derivative == "travelling":
        c_list = resolve_speeds(H, camera, c_list, speeds, stride)
    a1, a2, b = [], [], []
    for j, u in enumerate(H):
        uh = fourier(u, norm)
        sq = square_hat(u, norm)
        if derivative == "travelling":
            dt_uh = -1j * camera.k * c_list[j] * uh
        elif derivative == "fd":
            dt_uh = ddt_stencil(uh, camera.dt * stride)
            uh, sq = uh[2:-2], sq[2:-2]
        else:
            raise ValueError("derivative must be 'travelling' or 'fd'")
        a1.append(-1j * k * uh[:, q])
        a2.append(-1j * k * sq[:, q])
        b.append(dt_uh[:, q])
    A = np.stack([np.concatenate(a1).T, np.concatenate(a2).T], axis=-1)
    return A, np.concatenate(b).T, k


def solve(A, b):
    """The estimate X_bar_q = A_q^+ b_q, shape (modes, 2): columns (ell_bar, nu_bar)."""
    return np.einsum("qcs,qs->qc", np.linalg.pinv(A), b)


def _symbol(f, k, name="symbol"):
    """Evaluate a symbol given as a callable k -> values, or as a constant."""
    if callable(f):
        return np.asarray(f(k), dtype=float) * np.ones_like(k)
    if np.ndim(f) == 0:
        return float(f) * np.ones_like(k)
    raise TypeError(f"{name} must be a function of k (e.g. whithamDispersion) or a constant, "
                    f"got an array of shape {np.shape(f)}. Has a star import overwritten it?")


def true_symbols(k, ell_true, nu_true):
    """X_q = (ell(k_q), nu(k_q)), shape (modes, 2). Symbols may be callables or constants."""
    return np.stack([_symbol(ell_true, k, "ell_true"), _symbol(nu_true, k, "nu_true")],
                    axis=-1).astype(complex)


# ----------------------------------------------------------------------------------------------
# 2. The general theory (any data)
# ----------------------------------------------------------------------------------------------
def equation_error(A, b, X_true):
    """e = A_q X_q - b_q: how far the data are from satisfying the model exactly.

    For travelling waves this is -ik r_j e^{-ik c_j t}, with r_j the Newton residual;
    for evolved data it also contains time-stepping and time-derivative errors.
    """
    return np.einsum("qsc,qc->qs", A, X_true) - b


def scaled_condition(A):
    """Scaled condition number kappa_q = cond(A_tilde_q), with A_tilde = A D^{-1} (unit columns).

    Measures only the angle between the columns (Lemma 2): sigma_pm = sqrt(1 pm gamma),
    gamma = |cos angle(a_1, a_2)|,  kappa = sqrt((1+gamma)/(1-gamma)).
    Independent of the units of ell and nu, unlike cond(A_q).

    Returns dict(kappa, gamma, sigma_min, norm_a1, norm_a2).
    """
    n = np.linalg.norm(A, axis=1)                                       # (modes, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        A_n = A / np.where(n == 0, 1, n)[:, None, :]
        sv = np.linalg.svd(A_n, compute_uv=False)
        gamma = np.abs(np.einsum("qs,qs->q", A_n[..., 0].conj(), A_n[..., 1]))
        kappa = sv[:, 0] / sv[:, 1]
    return dict(kappa=kappa, gamma=gamma, sigma_min=sv[:, 1], norm_a1=n[:, 0], norm_a2=n[:, 1])


def error_representation(A, e):
    """Lemma 1: dX_q = -A_q^+ e exactly (if rank A_q = 2). Shape (modes, 2).

    Compare with the measured error X_bar - X_true: they agree to round-off
    when A, b and X_true are consistent.
    """
    return -np.einsum("qcs,qs->qc", np.linalg.pinv(A), e)


def harmful_part(A, e):
    """P_A e = A A^+ e: the part of the equation error inside range(A_q).

    Only this part moves the estimate, since dX = -A^+ e = -A^+ (P_A e). The rest, (I - P_A) e,
    is what the fit residual sees and is harmless. For exact travelling waves with two waves
    P_A e = e; for evolved data (time-stepping error) ||P_A e|| can be far smaller than ||e||.
    Needs the true symbols (through e). Shape (modes, samples).
    """
    return np.einsum("qsc,qc->qs", A, np.einsum("qcs,qs->qc", np.linalg.pinv(A), e))


def error_bound(A, e, project=True):
    """Theorem 1 (any data):

        |d ell_q| <= kappa_q / sqrt(1+gamma) * ||e|| / ||a_1||,
        |d nu_q|  <= kappa_q / sqrt(1+gamma) * ||e|| / ||a_2||,

    with kappa/sqrt(1+gamma) = 1/sigma_min(A_tilde). Product of the amplification (conditioning)
    and the noise-to-signal ratio of each column. Shape (modes, 2).

    project=True (default) uses ||P_A e|| in place of ||e||. This is still a rigorous bound
    (dX = -A^+ P_A e), and much sharper when part of e lies outside range(A_q), as it does
    for evolved data. project=False gives the bound in its original form.
    """
    s = scaled_condition(A)
    n_e = np.linalg.norm(harmful_part(A, e) if project else e, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = 1.0 / s["sigma_min"]
        return np.stack([amp * n_e / s["norm_a1"], amp * n_e / s["norm_a2"]], axis=-1)


def noise_to_signal(A, e, project=True):
    """The second factor of the bound: ||P_A e|| / ||a_i|| (or ||e|| / ||a_i||), shape (modes, 2).

    For travelling waves with two waves ||e||/||a_1|| = ||r|| / ||phi_hat||.
    """
    n_e = np.linalg.norm(harmful_part(A, e) if project else e, axis=1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        return n_e / np.linalg.norm(A, axis=1)


def roundoff_level(A, X_true):
    """eps * kappa_q * |X_{q,i}|: the error the solve itself adds, ASSUMING EXACT DATA.

    Not a measure of information: noise columns can have kappa ~ 1. Use the bound
    (or transport_ratio) to judge whether a mode carries information.
    """
    return EPS * scaled_condition(A)["kappa"][:, None] * np.abs(X_true)


def projected_residual(A, b):
    """The observable least-squares residual A X_bar - b = (I - P_A) e.

    It is orthogonal to the part of e that causes the error (dX = -A^+ P_A e), so it cannot
    estimate the error by itself. For two travelling waves it is zero up to round-off.
    Returns ||A X_bar - b|| per mode.
    """
    return np.linalg.norm(np.einsum("qsc,qc->qs", A, solve(A, b)) - b, axis=1)


# ----------------------------------------------------------------------------------------------
# 3. Travelling waves: weights, speed spread, closed-form condition number
# ----------------------------------------------------------------------------------------------
def wave_weights(H, camera, norm="forward", modes=None):
    """w_{j,q} = sum over frames |u_hat_j(k_q, t_n)|^2  (= R_j |phi_hat_j(k_q)|^2 for travelling waves).

    Shape (J, modes). A wave contributes to mode q in proportion to its weight there,
    so a wave whose spectrum has hit the noise floor stops contributing.
    """
    q, _ = positive_modes(camera) if modes is None else (modes, None)
    return np.array([np.sum(np.abs(fourier(u, norm)[:, q])**2, axis=0) for u in H])


def speed_statistics(H, c_list, camera, norm="forward"):
    """Weighted mean speed <c>_w and variance V = Var_w(c) per mode.

    V is the information that separates the model from transport: V = 0 for one wave,
    and V -> 0 when one wave dominates the mode.
    Returns dict(k, c_avg, V, w).
    """
    q, k = positive_modes(camera)
    w = wave_weights(H, camera, norm)
    c = np.asarray(c_list, dtype=float)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        c_avg = (w * c).sum(0) / w.sum(0)
        V = (w * (c - c_avg)**2).sum(0) / w.sum(0)
    return dict(k=k, c_avg=c_avg, V=V, w=w)


def condition_theory(H, c_list, camera, ell_true, norm="forward"):
    """Closed form for residual-free travelling waves (Proposition, lsq_error_bounds.tex):

        kappa = (|Delta| + sqrt(Delta^2 + V)) / sqrt(V),   Delta = <c>_w - ell(k),

    with the bounds  max(1, 2|Delta|/sqrt V) <= kappa <= 2|Delta|/sqrt V + 1.
    Returns dict(k, kappa, Delta, V).
    """
    s = speed_statistics(H, c_list, camera, norm)
    Delta = s["c_avg"] - _symbol(ell_true, s["k"], "ell_true")
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (np.abs(Delta) + np.sqrt(Delta**2 + s["V"])) / np.sqrt(s["V"])
    return dict(k=s["k"], kappa=kappa, Delta=Delta, V=s["V"])


def newton_residual(H, c_list, camera, ell_true, nu_true, frame=0, norm="forward"):
    """r_j(k) = (ell(k) - c_j) phi_hat_j + nu q_hat_j from one frame (the travelling-wave residual).

    Shape (J, modes). Uses only one frame, so it misses any time-stepping error in later
    frames; equation_error() uses all frames.
    """
    q, k = positive_modes(camera)
    r = []
    for u, c in zip(H, c_list):
        u0 = np.asarray(u)[[frame]]
        r.append(((_symbol(ell_true, k) - c) * fourier(u0, norm)[0, q]
                  + _symbol(nu_true, k) * square_hat(u0, norm)[0, q]))
    return np.array(r)


# ----------------------------------------------------------------------------------------------
# 4. The transport limit
# ----------------------------------------------------------------------------------------------
def transport_ratio(A, e, H, c_list, camera, norm="forward", project=True):
    """rho_q = (||P_A e|| / ||a_1||) / sqrt(V)   (= ||r|| / (sqrt V ||phi_hat||) for two exact
    travelling waves). With project=False, ||e|| is used, which overstates rho for evolved data.

    Every travelling wave satisfies u_t + c u_x = 0, so (ell, nu) = (<c>_w, 0) fits the data
    with least-squares cost k^2 V ||phi_hat||^2, while the true symbols cost ||e||^2 = k^2 ||r||^2.
    rho >~ 1: transport fits as well as the model, the mode carries no information about
    (ell, nu), and the estimate collapses to (<c>_w, 0). Also: relative nu bound ~ sqrt(2) rho.
    """
    s = speed_statistics(H, c_list, camera, norm)
    with np.errstate(divide="ignore", invalid="ignore"):
        return noise_to_signal(A, e, project)[:, 0] / np.sqrt(s["V"])


def transport_fit(H, c_list, camera, ell_true, nu_true, norm="forward"):
    """The trivial fit (<c>_w, 0) and its error against the true symbols, per mode.

    On the plateau the measured error equals this. Returns dict(k, ell, nu, err_ell, err_nu).
    """
    s = speed_statistics(H, c_list, camera, norm)
    k = s["k"]
    return dict(k=k, ell=s["c_avg"], nu=np.zeros_like(k),
                err_ell=np.abs(_symbol(ell_true, k) - s["c_avg"]), err_nu=np.abs(_symbol(nu_true, k)))


def mode_lost(bound, X_true):
    """Criterion: symbol i is lost at mode q when the bound reaches the size of the symbol,
    bound_{q,i} >= |X_{q,i}|. Shape (modes, 2), boolean."""
    with np.errstate(invalid="ignore"):
        return bound >= np.abs(X_true)


# ----------------------------------------------------------------------------------------------
# 5. A priori estimate from the spectrum alone
# ----------------------------------------------------------------------------------------------
def noise_floor(H, camera, n_tail=6, norm="forward"):
    """eta_j: noise level of each wave's spectrum, the median |u_hat| over the n_tail modes
    just below Nyquist (frame 0). Shape (J,). Meaningful only if the spectrum has flattened there."""
    N = camera.N
    tail = np.arange(N // 2 - n_tail, N // 2)
    return np.array([np.median(np.abs(fourier(np.asarray(u)[[0]], norm)[0, tail])) for u in H])


# ----------------------------------------------------------------------------------------------
# 6. Everything in one table
# ----------------------------------------------------------------------------------------------
def analyse(H, c_list, camera, ell_true, nu_true, derivative="travelling", stride=1,
            norm="forward", speeds="given"):
    """One DataFrame per positive mode with the estimate, the measured error and every
    theoretical quantity:

        ell_bar, nu_bar          estimate A^+ b
        err_ell, err_nu          measured |X_bar - X|
        repr_ell, repr_nu        |(-A^+ e)_i|            (Lemma 1, should equal err)
        bound_ell, bound_nu      Theorem 1 with ||P_A e||   (bound_full_*: with ||e||)
        kappa, gamma             scaled condition number, |cos| of the column angle
        kappa_theory             closed form (travelling waves)
        nsr_ell, nsr_nu          ||e|| / ||a_i||
        roundoff_ell, _nu        eps kappa |X|
        c_avg, V, rho            mean speed, speed variance, transport ratio (rho_full: with ||e||)
        lost_ell, lost_nu        bound >= |X|

    speeds="measured" replaces c_list by the propagation speeds measured from the frames, both in
    b (travelling derivative) and in <c>_w, V and the closed-form kappa. The speeds used are in
    df.attrs["speeds"].
    """
    c_list = resolve_speeds(H, camera, c_list, speeds, stride)
    A, b, k = build_system(H, camera, c_list, derivative, stride, norm)
    X = true_symbols(k, ell_true, nu_true)
    Xb = solve(A, b)
    e = equation_error(A, b, X)
    s = scaled_condition(A)
    dX = error_representation(A, e)
    bd = error_bound(A, e)
    bd_full = error_bound(A, e, project=False)
    nsr = noise_to_signal(A, e)
    fp = roundoff_level(A, X)
    st = speed_statistics(H, c_list, camera, norm)
    ct = condition_theory(H, c_list, camera, ell_true, norm)
    rho = transport_ratio(A, e, H, c_list, camera, norm)
    rho_full = transport_ratio(A, e, H, c_list, camera, norm, project=False)
    lost = mode_lost(bd, X)

    df = pd.DataFrame(dict(
        k=k, ell_bar=Xb[:, 0].real, nu_bar=Xb[:, 1].real,
        err_ell=np.abs(Xb[:, 0] - X[:, 0]), err_nu=np.abs(Xb[:, 1] - X[:, 1]),
        repr_ell=np.abs(dX[:, 0]), repr_nu=np.abs(dX[:, 1]),
        bound_ell=bd[:, 0], bound_nu=bd[:, 1],
        bound_full_ell=bd_full[:, 0], bound_full_nu=bd_full[:, 1],
        kappa=s["kappa"], gamma=s["gamma"], kappa_theory=ct["kappa"],
        nsr_ell=nsr[:, 0], nsr_nu=nsr[:, 1],
        roundoff_ell=fp[:, 0], roundoff_nu=fp[:, 1],
        c_avg=st["c_avg"], V=st["V"], rho=rho, rho_full=rho_full,
        lost_ell=lost[:, 0], lost_nu=lost[:, 1],
    ))
    df.attrs["speeds"] = [float(c) for c in c_list]       # a list: pandas compares attrs on concat
    return df