"""The RF side of an acquisition: the schedule of pulses (:class:`RFEvent`) and the played envelope
(:class:`B1Pulse`).

:class:`RFEvent` is the one spelling of a pulse -- the instant, the flip, the coherence label, the B1
axis, the duration, the carrier offset, and optionally the :class:`B1Pulse` that is its shape. Every
builder emits it, every reader reads it. :class:`RFSchedule` is the schedule -- the events in time
order, valid by construction, and the one place the coherence mask, the spin-echo sign, the refocus and
mixing times are derived from them. The only dict an event is ever read from is its own
:meth:`RFEvent.to_dict` record. :class:`B1Pulse` is the RF analogue of the gradient array ``G``:
the base representation is the *actual* transmit field

    B1(t) = B1x(t) + i B1y(t)   in Tesla, on a uniform raster dt,

NOT an idealised flip angle, and NOT the transverse-coherence mask a ``ScannerSequence``
derives (``chi_perp``, which describes a pulse's *effect* — which intervals are
transverse vs longitudinal). ``B1Pulse`` describes the pulse you actually play on the
coil, with the same status the ``G(t)`` array has for gradients: it is the ground truth,
and the constructors are conveniences on top of it — simple shapes (hard / windowed_sinc /
from_samples) and B1-robust ones (adiabatic_hs, adiabatic_half_passage, bir4, composite) that
also serve as warm starts for dmipy-design's RF optimiser.

Deliverability is the RF mirror of the gradient slew/amplitude limits: the peak |B1|,
the B1+rms / SAR proxy, and the transmit raster are read from
``acquisition.scanner_constants`` (per-vendor ``rf`` + ``safety`` catalogue), never
hard-coded.

The forward is a single-spin Bloch integrator (``bloch_simulate`` / ``slice_profile``)
that maps B1(t) -> magnetisation across an ensemble of off-resonance, B1+ transmit
scaling, and (for slice-selective pulses) spatial position. Crucially it does NOT
renormalise to a prescribed flip: the flip that emerges is whatever ``gamma * integral
B1 dt`` and the off-resonance tilt produce. This is exactly the object DeepRF (Shin et
al., Nat. Mach. Intell. 2021) designs: a complex envelope on a ~10 us raster,
peak-B1/SAR constrained, scored by a Bloch-simulated magnetisation profile.
"""

from dataclasses import dataclass
import numpy as np

from dmipy_analytic.constants import GAMMA                       # rad / (s * T)
from . import scanner_constants as scc

_SIGN_TOL_S = 1e-12          # a sample this close to a pulse instant is AT it (rounding of i * dt) ...
_SHARE_DECIMALS = 12         # a share is kept to a trillionth of a step: a pulse at a step's middle to rounding is AT it, and its gate 0
_SIGN_TOL_STEPS = 1e-6       # ... but never closer than this fraction of the grid step to a neighbour


def _grid_tol(t, tol=None):
    """How close a sample of ``t`` must be to a pulse instant to be AT it (:meth:`RFSchedule.sign`)."""
    if tol is not None:
        return tol
    step = float(np.min(np.diff(t))) if t.size > 1 and np.all(np.diff(t) > 0.0) else float("inf")
    return min(_SIGN_TOL_S, _SIGN_TOL_STEPS * step)


def pulse_in_step(t_grid, t_s, tol=None):
    """Where an instant ``t_s`` falls between the samples of a grid: ``(k, f)``, the step ``[t_k, t_{k+1})`` that holds
    it strictly inside and ``f`` in (0, 1) the share of that step BEFORE it (to a trillionth); ``None`` when it is on a sample (to
    ``tol``, as :meth:`RFSchedule.sign` reads it), or outside the steps of the grid. The one rule of a refocusing
    pulse between samples: the step that holds it counts ``f`` of its time before and ``1 - f`` after, so a gate
    that flips there has the value ``(2 f - 1)`` times its value before (:meth:`RFSchedule.step_sign`), and the
    pathway gates of :mod:`dmipy_replay.replay.pathways` mix their two signs by the same shares."""
    t = np.asarray(t_grid, dtype=np.float64)
    if t.size < 2:
        return None
    tol = _grid_tol(t, tol)
    k = int(np.searchsorted(t, t_s, side="right")) - 1
    if k < 0 or k >= t.size - 1:
        return None
    before, after = t_s - t[k], t[k + 1] - t_s
    if before <= tol or after <= tol:
        return None
    return k, round(float(before / (t[k + 1] - t[k])), _SHARE_DECIMALS)


@dataclass
class B1Pulse:
    """A complex transmit waveform B1(t) in Tesla on a uniform raster dt.

    Attributes
    ----------
    b1 : np.ndarray, complex, shape (n,)
        B1x + i*B1y in Tesla at each raster sample.  The rotation axis at sample k
        is along the phase angle(b1[k]); the instantaneous nutation rate is
        gamma*|b1[k]|.
    dt : float
        Raster (dwell) time in seconds.  Typical transmit raster is ~1-10 us.
    label : str
        Free-form tag ('exc', 'refocus', 'inv', ...).  Not used by the physics.
    """
    b1: np.ndarray
    dt: float
    label: str = ""
    flip_deg: float | None = None   # design flip (deg), required when a varying-phase pulse is scheduled

    def __post_init__(self):
        self.b1 = np.asarray(self.b1, dtype=np.complex128)
        if self.b1.ndim != 1:
            raise ValueError("b1 must be 1-D (n_samples,)")
        self.dt = float(self.dt)

    # ── geometry / basic quantities ──────────────────────────────────────────
    @property
    def n(self):
        return self.b1.shape[0]

    @property
    def duration(self):
        """Pulse duration in seconds."""
        return self.n * self.dt

    @property
    def times(self):
        """Sample times (s), left edge of each raster step."""
        return np.arange(self.n) * self.dt

    @property
    def magnitude(self):
        """|B1(t)| in Tesla."""
        return np.abs(self.b1)

    @property
    def phase(self):
        """angle(B1(t)) in radians."""
        return np.angle(self.b1)

    @property
    def peak_b1(self):
        """Peak |B1| in Tesla -- the amplitude-limited quantity."""
        return float(np.max(np.abs(self.b1))) if self.n else 0.0

    @property
    def b1_rms(self):
        """Root-mean-square B1 over the pulse, in Tesla (drives B1+rms / SAR)."""
        return float(np.sqrt(np.mean(np.abs(self.b1) ** 2))) if self.n else 0.0

    @property
    def sar_proxy(self):
        """Integral of |B1|^2 dt (T^2 s) -- proportional to deposited RF energy / SAR."""
        return float(np.sum(np.abs(self.b1) ** 2) * self.dt)

    def _linear_envelope(self) -> tuple[np.ndarray, float] | None:
        """Project onto the strongest sample's axis, allowing either sign along it.

        The perpendicular residual must be at most 1e-7 of the peak B1 at every
        dwell. This allows rounding of complex samples and phase shapes, including
        near zero crossings. A design flip may choose the orientation of the axis.
        """
        peak = self.peak_b1
        if peak == 0.0:
            return self.b1.real, 0.0
        axis = self.b1[np.argmax(self.magnitude)] / peak
        aligned = self.b1 * np.conj(axis)
        if np.max(np.abs(aligned.imag)) > 1e-7 * peak:
            return None
        envelope = aligned.real
        if self.flip_deg is not None and self.flip_deg * envelope.sum() < 0.0:
            envelope, axis = -envelope, -axis
        return envelope, float(np.angle(axis))

    @property
    def total_nutation_rad(self):
        """Gamma times the integral of |B1|, in radians."""
        return float(GAMMA * self.magnitude.sum() * self.dt)

    @property
    def total_nutation_deg(self):
        return np.degrees(self.total_nutation_rad)

    @property
    def nominal_flip_rad(self):
        """Signed area for a constant-phase axis, or the declared design flip."""
        linear = self._linear_envelope()
        if linear is not None:
            return float(GAMMA * linear[0].sum() * self.dt)
        if self.flip_deg is None or not np.isfinite(self.flip_deg):
            raise ValueError("flip_deg is required for a phase-varying B1Pulse")
        return float(np.deg2rad(self.flip_deg))

    @property
    def nominal_flip_deg(self):
        return np.degrees(self.nominal_flip_rad)

    @property
    def max_slew_b1(self):
        """Max |dB1/dt| in T/s -- the RF-amplifier envelope rate (modulation bandwidth)."""
        if self.n < 2:
            return 0.0
        return float(np.max(np.abs(np.diff(self.b1))) / self.dt)

    # ── constructors ─────────────────────────────────────────────────────────
    @classmethod
    def from_samples(cls, b1, dt, label="", *, flip_deg=None):
        """Wrap an explicit complex (or real) B1(t) array in Tesla."""
        return cls(b1=b1, dt=dt, label=label, flip_deg=flip_deg)

    @classmethod
    def from_magnitude_phase(cls, mag_T, phase_rad, dt, label="", *, flip_deg=None):
        """Build B1(t) from magnitude (Tesla) and phase (rad) arrays."""
        mag = np.asarray(mag_T, float)
        ph = np.zeros_like(mag) if phase_rad is None else np.asarray(phase_rad, float)
        return cls(b1=mag * np.exp(1j * ph), dt=dt, label=label, flip_deg=flip_deg)

    @classmethod
    def hard(cls, flip_deg, duration, dt, phase_deg=0.0, label="hard"):
        """Constant-amplitude rectangular pulse of the given flip and duration.

        Amplitude solved from gamma*B1*duration = flip, i.e. B1 = flip/(gamma*duration).
        This is the deliverable analogue of an instantaneous hard pulse."""
        n = max(1, int(round(float(duration) / float(dt))))
        flip = np.deg2rad(float(flip_deg))
        amp = flip / (GAMMA * n * float(dt))                  # T, exact for the discretised area
        b1 = np.full(n, amp, dtype=np.complex128) * np.exp(1j * np.deg2rad(phase_deg))
        return cls(b1=b1, dt=dt, label=label, flip_deg=float(flip_deg))

    @classmethod
    def windowed_sinc(cls, flip_deg, duration, dt, time_bw=4.0, n_zeros=None,
                      window="hamming", phase_deg=0.0, label="sinc"):
        """Apodised sinc envelope (the standard slice-selective excitation/refocus shape).

        ``time_bw`` is the time-bandwidth product (number of side-lobe zero crossings
        sets the slice sharpness).  The amplitude is scaled so the signed area
        gives ``flip_deg`` on resonance."""
        n = max(3, int(round(float(duration) / float(dt))))
        nz = float(n_zeros) if n_zeros is not None else float(time_bw) / 2.0
        x = np.linspace(-nz, nz, n)
        env = np.sinc(x)
        if window == "hamming":
            env = env * (0.54 + 0.46 * np.cos(np.pi * x / nz))
        elif window in (None, "none", "rect"):
            pass
        else:
            raise ValueError(f"unknown window {window!r}")
        flip = np.deg2rad(float(flip_deg))
        area = GAMMA * np.sum(env) * float(dt)
        if area == 0.0:
            raise ValueError("windowed_sinc: signed B1 area is zero")
        amp = flip / area
        b1 = (env * amp).astype(np.complex128) * np.exp(1j * np.deg2rad(phase_deg))
        return cls(b1=b1, dt=dt, label=label, flip_deg=float(flip_deg))

    @classmethod
    def gaussian(cls, duration, dt, *, flip_deg, sigma=None, time_bandwidth=None, phase_deg=0.0,
                 label="gaussian"):
        """Gaussian envelope ``exp(-t^2 / 2 sigma^2)`` centred in ``duration``, truncated at its ends.

        Give exactly one of ``sigma`` (s) or ``time_bandwidth``.  ``time_bandwidth`` is the
        duration times the full width at half maximum of the *untruncated* spectrum's amplitude,
        ``TBW = duration * sqrt(2 ln 2) / (pi * sigma)``, so ``sigma = duration * sqrt(2 ln 2) /
        (pi * TBW)``.  Samples sit at the raster-cell midpoints, ``n = round(duration / dt)`` of them,
        and go through :meth:`from_samples`.  The amplitude is solved on the *truncated, discretised*
        area, ``gamma * sum(B1) * dt = flip``, so the requested flip holds after truncation.

        In the small-tip regime the profile is the Fourier transform of the envelope:
        ``|Mxy(f)| ≈ flip * exp(-2 pi^2 sigma^2 f^2)`` for a pulse many sigma long (untruncated
        approximation).

        Normalising relative to the nearest midpoint keeps its weight at one for every positive
        finite ``sigma``.  For widths far below ``dt``, the other weights round to zero and the
        full flip is carried by the central sample (odd raster) or shared equally by the two
        central samples (even raster)."""
        if (sigma is None) == (time_bandwidth is None):
            raise ValueError("gaussian needs exactly one of sigma or time_bandwidth")
        duration, dt = float(duration), float(dt)
        if not (np.isfinite(duration) and duration > 0):
            raise ValueError(f"duration must be positive and finite, got {duration}")
        if not (np.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be positive and finite, got {dt}")
        n = int(round(duration / dt))
        if n < 3:
            raise ValueError(f"duration {duration} s holds fewer than 3 samples of dt {dt} s")
        if sigma is None:
            if not (np.isfinite(time_bandwidth) and time_bandwidth > 0):
                raise ValueError("time_bandwidth must be positive")
            sigma = duration * np.sqrt(2.0 * np.log(2.0)) / (np.pi * float(time_bandwidth))
        sigma = float(sigma)
        if not (np.isfinite(sigma) and sigma > 0):
            raise ValueError("sigma must be positive and finite")
        t = np.abs((np.arange(n) - (n - 1) / 2) * dt)
        nearest = t.min()
        # Factor t**2 - nearest**2 before dividing by sigma. Separate square roots
        # keep the product in units of time, with an exact zero at the nearest samples.
        distance = np.sqrt(t - nearest) * np.sqrt(t + nearest)
        with np.errstate(over="ignore", under="ignore"):  # tails below floating-point range vanish
            env = np.exp(-0.5 * (distance / sigma) ** 2)
        amp = np.deg2rad(float(flip_deg)) / (GAMMA * np.sum(env) * dt)      # T, exact for the discretised area
        pulse = cls.from_samples(env * amp * np.exp(1j * np.deg2rad(phase_deg)), dt, label=label)
        pulse.flip_deg = float(flip_deg)
        return pulse

    # ── adiabatic / composite shapes (B1-robust) ──────────────────────────────
    @classmethod
    def adiabatic_hs(cls, duration, dt, *, peak_b1, mu=4.0, beta=5.3, label="adiabatic_hs"):
        """Hyperbolic-secant adiabatic full passage (Silver, Joseph & Hoult 1985).

        ``B1(t) = peak_b1 · sech(βτ)^(1+iμ)`` over ``τ = 2t/T − 1 ∈ [−1, 1]``: a sech amplitude
        with a tanh frequency sweep of bandwidth ``≈ 2μβ/(πT)``.  A B1-robust inversion /
        refocusing pulse — the magnetisation follows the swept effective field to −z regardless
        of ``B1⁺`` (above the adiabatic threshold).  ``peak_b1`` is the peak amplitude (Tesla);
        raise it or lengthen ``duration`` for stronger adiabaticity."""
        n = max(3, int(round(float(duration) / float(dt))))
        tau = np.linspace(-1.0, 1.0, n)
        sech = 1.0 / np.cosh(beta * tau)
        b1 = peak_b1 * sech * np.exp(1j * mu * np.log(sech + 1e-300))
        return cls(b1=b1.astype(np.complex128), dt=dt, label=label, flip_deg=180.0)

    @classmethod
    def adiabatic_half_passage(cls, duration, dt, *, peak_b1, beta=6.0, kappa=np.arctan(20.0),
                               sweep_hz=1.0e4, label="ahp"):
        """Adiabatic half-passage: a B1-insensitive 90° excitation (+z → transverse).

        Amplitude ramps ``0 → peak_b1`` (tanh) while the frequency sweeps ``+sweep_hz → 0``
        (tan), so the effective field rotates from +z into the transverse plane and the
        magnetisation follows it — B1-insensitively.  Half of an adiabatic full passage; the
        building block of BIR-4."""
        n = max(3, int(round(float(duration) / float(dt))))
        tau = np.linspace(0.0, 1.0, n)
        amp = peak_b1 * np.tanh(beta * tau)
        freq = sweep_hz * np.tan(kappa * (1.0 - tau)) / np.tan(kappa)
        phase = np.cumsum(2.0 * np.pi * freq * float(dt))
        return cls(b1=(amp * np.exp(1j * phase)).astype(np.complex128), dt=dt, label=label,
                   flip_deg=90.0)

    @classmethod
    def bir4(cls, flip_deg, duration, dt, *, peak_b1, beta=6.0, kappa=np.arctan(20.0),
             sweep_hz=1.0e4, label="bir4"):
        """BIR-4: a B1-insensitive rotation by an ARBITRARY angle (Garwood & Ke 1991).

        Four adiabatic half-passages (``adiabatic_half_passage`` shape) with the frequency sweep
        sign-alternated across segments and two phase jumps of ``φ = flip_deg/2`` on the middle
        two segments; the net flip is ``≈ flip_deg`` and it is held across a wide ``B1⁺`` range
        (unlike a full passage, which only inverts).  ``peak_b1`` is the peak amplitude (T)."""
        n = max(8, int(round(float(duration) / float(dt))))
        q = n // 4
        tau = np.linspace(0.0, 1.0, q)
        amp0 = np.tanh(beta * tau)
        fr0 = sweep_hz * np.tan(kappa * (1.0 - tau)) / np.tan(kappa)
        fm = (1.0, -1.0, 1.0, -1.0)
        phi = np.deg2rad(float(flip_deg) / 2.0)
        pj = (0.0, phi, phi, 0.0)
        amp = np.concatenate([amp0[::-1] if k % 2 else amp0 for k in range(4)])
        fr = np.concatenate([(fr0[::-1] if k % 2 else fr0) * fm[k] for k in range(4)])
        jump = np.concatenate([np.full(q, pj[k]) for k in range(4)])
        gph = np.cumsum(2.0 * np.pi * fr * float(dt))
        b1 = peak_b1 * amp * np.exp(1j * (gph + jump))
        return cls(b1=b1.astype(np.complex128), dt=dt, label=label, flip_deg=float(flip_deg))

    @classmethod
    def composite(cls, segments, dt, *, peak_b1, label="composite", flip_deg=None):
        """Composite pulse: a sequence of constant-amplitude hard sub-pulses.

        ``segments`` is a list of ``(flip_deg, phase_deg)``; each is a hard pulse at ``peak_b1``
        with duration ``|flip| / (γ·peak_b1)``, concatenated.  Robustness comes from the phase
        pattern (e.g. Levitt's ``[(90, 0), (180, 90), (90, 0)]`` inversion).
        Supply the net design ``flip_deg`` when the segment axes are not collinear."""
        parts = []
        for tip, phase_deg in segments:
            dur = abs(np.deg2rad(float(tip))) / (GAMMA * float(peak_b1))
            parts.append(cls.hard(tip, dur, dt, phase_deg=phase_deg).b1)
        pulse = cls.from_samples(np.concatenate(parts), dt, label=label, flip_deg=flip_deg)
        if pulse._linear_envelope() is None and (flip_deg is None or not np.isfinite(flip_deg)):
            raise ValueError("flip_deg is required for a phase-varying composite pulse")
        return pulse

    # ── deliverability (read limits from scanner_constants) ───────────────────
    def deliverability(self, model, *, coil="body", tol=1.02):
        """Return a dict of deliverability checks against a vendor scanner.

        Reads peak-B1 (rf catalogue) and, when available, the IEC B1+rms / raster.
        ``tol`` allows a small (2%) numerical margin, matching the gradient checks.
        """
        peak_name = f"peak_B1_{coil}_coil"
        peak_lim = scc.get_limit(model, "rf", peak_name, si=True)     # Tesla (raises if absent)
        try:                                                          # raster not catalogued for every vendor
            raster = scc.get_limit(model, "rf", "rf_raster_time", si=True)
        except KeyError:
            raster = None
        rep = {
            "model": model,
            "peak_b1_T": self.peak_b1,
            "peak_b1_limit_T": peak_lim,
            "peak_b1_ok": self.peak_b1 <= peak_lim * tol,
            "raster_s": self.dt,
            "raster_limit_s": raster,
            "raster_ok": (raster is None) or (self.dt >= raster / tol),
            "b1_rms_T": self.b1_rms,
            "sar_proxy_T2s": self.sar_proxy,
            "duration_s": self.duration,
            "nominal_flip_deg": self.nominal_flip_deg,
            "total_nutation_deg": self.total_nutation_deg,
        }
        rep["deliverable"] = bool(rep["peak_b1_ok"] and rep["raster_ok"])
        return rep

    def is_deliverable(self, model, *, coil="body", tol=1.02):
        return self.deliverability(model, coil=coil, tol=tol)["deliverable"]


# ── Bloch forward: B1(t) -> magnetisation over an ensemble ────────────────────
def bloch_simulate(pulse, df_hz=0.0, b1_scale=1.0, M0=None, T1=np.inf, T2=np.inf,
                   return_history=False):
    """Integrate the Bloch equation for ``pulse`` over an ensemble of spins.

    Each spin is defined by an off-resonance ``df_hz`` (Hz) and a B1+ transmit
    multiplier ``b1_scale``; both broadcast to a common ensemble shape (E,).  The
    per-step rotation is the standard hard-step (Rodrigues) about the effective field

        n = ( gamma*B1x*b1_scale*dt , gamma*B1y*b1_scale*dt , 2*pi*df*dt )   [rad]

    (an RF nutation increment plus the free-precession about z over the step).  No flip
    renormalisation: the flip is whatever the field produces.

    Parameters
    ----------
    pulse : B1Pulse
    df_hz : float or array        off-resonance per spin (Hz)
    b1_scale : float or array     B1+ transmit multiplier per spin (1.0 = ideal)
    M0 : array (3,) or (3, E)     initial magnetisation (default +z)
    T1, T2 : float                relaxation times (s); default inf (design limit)
    return_history : bool         also return M at every step, shape (n+1, 3, E)

    Returns
    -------
    Mxy : complex array (E,)       transverse magnetisation at end (Mx + i My)
    Mz  : array (E,)               longitudinal magnetisation at end
    (history) : (n+1, 3, E) if return_history
    """
    df = np.asarray(df_hz, float)
    bs = np.asarray(b1_scale, float)
    E = int(np.broadcast(df, bs).size)
    df = np.broadcast_to(df, (E,)).astype(float)
    bs = np.broadcast_to(bs, (E,)).astype(float)

    M = np.zeros((3, E), float)
    if M0 is None:
        M[2] = 1.0
    else:
        M0 = np.asarray(M0, float)
        M[:] = M0[:, None] if M0.ndim == 1 else M0

    dt = pulse.dt
    nz0 = 2.0 * np.pi * df * dt                               # off-resonance z-rotation / step
    e1 = np.exp(-dt / T1) if np.isfinite(T1) else 1.0
    e2 = np.exp(-dt / T2) if np.isfinite(T2) else 1.0

    hist = None
    if return_history:
        hist = np.empty((pulse.n + 1, 3, E), float)
        hist[0] = M

    for k in range(pulse.n):
        b1k = pulse.b1[k]
        nx = GAMMA * (b1k.real * bs) * dt
        ny = GAMMA * (b1k.imag * bs) * dt
        nzk = nz0                                            # (E,)
        theta = np.sqrt(nx * nx + ny * ny + nzk * nzk)
        # Rodrigues; guard theta=0
        small = theta < 1e-30
        th = np.where(small, 1.0, theta)
        kx, ky, kz = nx / th, ny / th, nzk / th
        c = np.cos(th)
        s = np.sin(th)
        omc = 1.0 - c
        Mx, My, Mz = M[0], M[1], M[2]
        kdotM = kx * Mx + ky * My + kz * Mz
        # cross product k x M
        cx = ky * Mz - kz * My
        cy = kz * Mx - kx * Mz
        cz = kx * My - ky * Mx
        Mx2 = Mx * c + cx * s + kx * kdotM * omc
        My2 = My * c + cy * s + ky * kdotM * omc
        Mz2 = Mz * c + cz * s + kz * kdotM * omc
        # where theta ~ 0, rotation is identity
        Mx2 = np.where(small, Mx, Mx2)
        My2 = np.where(small, My, My2)
        Mz2 = np.where(small, Mz, Mz2)
        # relaxation over the step (decay toward +z equilibrium = 1)
        M = np.stack([Mx2 * e2, My2 * e2, Mz2 * e1 + (1.0 - e1)])
        if return_history:
            hist[k + 1] = M

    Mxy = M[0] + 1j * M[1]
    if return_history:
        return Mxy, M[2], hist
    return Mxy, M[2]


def slice_profile(pulse, slice_gradient, positions_m, df_hz=0.0, b1_scale=1.0,
                  **kw):
    """Slice profile: magnetisation vs spatial position along the slice axis.

    A slice-select gradient ``slice_gradient`` (T/m) makes a spin at position z see
    an extra off-resonance gamma*Gss*z, i.e. (gamma/2pi)*Gss*z Hz; this is added to
    any intrinsic ``df_hz``.  Returns (positions_m, Mxy, Mz)."""
    z = np.asarray(positions_m, float)
    df_slice = (GAMMA / (2.0 * np.pi)) * float(slice_gradient) * z   # Hz
    Mxy, Mz = bloch_simulate(pulse, df_hz=df_slice + np.asarray(df_hz, float),
                             b1_scale=b1_scale, **kw)
    return z, Mxy, Mz


# ── the RF schedule: one event dialect ────────────────────────────────────────────────────────────
def rf_carrier_phase(offset_hz, pulse_start, pulse_end, left, right, *, atol=0.0):
    """Carrier contribution in radians to free precession over ``(left, right]``.

    All times are in seconds on the same clock, with the original, unclipped pulse
    endpoints. Pass scalars for a step or arrays for pieces. During the pulse the
    rotating frame subtracts ``2*pi*offset_hz`` from the physical precession rate.
    At its end the accumulated carrier phase is added back by the piece that owns
    that endpoint. Adjacent pieces use the same phase at their shared edge, even
    across replay windows. ``atol`` is the caller's time-grid rounding tolerance.
    """
    times = np.stack(np.broadcast_arrays(left, right))
    elapsed = np.where(times < pulse_end - atol, np.maximum(times - pulse_start, 0.0), 0.0)
    return -2.0 * np.pi * offset_hz * (elapsed[1] - elapsed[0])


@dataclass(frozen=True, eq=False)
class RFEvent:
    """One pulse of a sequence's RF schedule: the one dialect every builder emits and every reader reads.

    ``t_s`` is the pulse's instant (the centre of a finite pulse), ``flip_deg`` its nominal flip, ``label``
    the coherence role the schedule readers key on (``'Mz→Mxy'`` excitation, ``'store'`` / ``'recall'`` of
    a stimulated echo, ``'refocus'``), ``axis_deg`` the B1 phase (0 = x, 90 = y), ``duration_s`` the pulse
    length (0 is the instantaneous hard pulse), ``offset_hz`` the carrier offset. ``envelope`` is the played
    ``B1(t)`` as a :class:`B1Pulse`; when given it IS the shape: ``duration_s`` is its length, ``flip_deg``
    is derived from its signed area for a constant-phase axis. A varying-phase pulse requires a design
    flip on the event or the envelope. Stated values must agree with the corresponding envelope values.
    ``chi_perp`` follows on the ``ScannerSequence`` that carries the schedule.

    :meth:`flip_split` is the one place a pulse becomes what a grid does with it; both rasterisers
    (dmipy-sim's ``engine.bloch._build_rf_schedule``, dmipy-sim's ``replay.trajectories._bloch_timeline``)
    read it, so a hard pulse, a finite hard pulse and a shaped pulse are the same object at three settings.
    A sequence's pulses live in an :class:`RFSchedule`.

    ``axis_deg`` is the B1 phase at the start of the pulse, ``offset_hz`` advances it
    during the pulse, and replay returns to the original frame at the pulse's end.
    For a symmetric pulse of length ``T`` and centre phase ``phase`` in degrees, use
    ``axis_deg = phase - 180*f*T``. For a carrier running continuously from reference
    time ``t_ref`` with phase ``phase_ref``, use ``axis_deg = phase_ref + 360*f*(t_start - t_ref)``
    at each pulse's start ``t_start`` (``f = offset_hz``).

    Version note. The sign of ``offset_hz`` changes. Remove any compensation for the
    former sign. A positive offset is resonant with a positive field offset.
    """
    t_s: float
    flip_deg: float = None
    label: str = ""
    axis_deg: float = 0.0
    duration_s: float = 0.0
    offset_hz: float = 0.0
    envelope: B1Pulse = None

    def __post_init__(self):
        _set = lambda k, v: object.__setattr__(self, k, v)
        _set("t_s", float(self.t_s)); _set("label", str(self.label or ""))
        _set("axis_deg", float(self.axis_deg or 0.0)); _set("offset_hz", float(self.offset_hz or 0.0))
        dur = float(self.duration_s or 0.0)
        if dur < 0.0:
            raise ValueError("duration_s must be >= 0")
        if self.envelope is not None:
            env = self.envelope
            if not isinstance(env, B1Pulse):
                raise TypeError(f"envelope must be a B1Pulse, got {type(env).__name__}")
            if dur > 0.0 and abs(dur - env.duration) > 1e-9 * max(dur, env.duration):
                raise ValueError(f"duration_s = {dur:.6g} s disagrees with the envelope's {env.duration:.6g} s")
            dur = env.duration
            if env._linear_envelope() is not None or env.flip_deg is not None or self.flip_deg is None:
                nominal = env.nominal_flip_deg
                if self.flip_deg is None:
                    _set("flip_deg", float(nominal))
                elif not np.isclose(self.flip_deg, nominal, rtol=1e-6, atol=1e-6):
                    raise ValueError(f"flip_deg = {self.flip_deg:.6g} disagrees with the envelope's "
                                     f"nominal flip = {nominal:.6g} deg")
        if self.flip_deg is None or not np.isfinite(self.flip_deg):
            raise ValueError("an RFEvent needs a finite flip_deg, or an envelope to derive it from")
        _set("flip_deg", float(self.flip_deg)); _set("duration_s", dur)

    @property
    def is_hard(self):
        return self.duration_s == 0.0

    @property
    def window(self):
        """``(t0, t1)`` the pulse occupies; a hard pulse occupies its instant."""
        return self.t_s - self.duration_s / 2.0, self.t_s + self.duration_s / 2.0

    def flip_split(self, nsub):
        """``(dflips_rad, axes_rad)`` of the ``nsub`` sub-rotations that make up this pulse, in time order.

        Without an envelope the flip splits evenly about one axis. A collinear envelope contributes
        its signed area in each window about its common axis. With varying phase each window contributes
        its played nutation about the phase of its complex area. The latter is a raster approximation
        and converges to the played rotations as the windows resolve the envelope.
        """
        nsub = max(1, int(nsub))
        total, ax0 = np.deg2rad(self.flip_deg), np.deg2rad(self.axis_deg)
        env = self.envelope
        if env is None:
            return np.full(nsub, total / nsub), np.full(nsub, ax0)
        grid = np.arange(env.n + 1, dtype=np.float64)
        edges = np.linspace(0.0, env.n, nsub + 1)

        def integral(samples):
            return env.dt * np.diff(np.interp(edges, grid, np.r_[0.0, np.cumsum(samples)]))

        linear = env._linear_envelope()
        if linear is not None:
            samples, phase = linear
            return GAMMA * integral(samples), np.full(nsub, ax0 + phase)
        area = integral(env.b1)
        return GAMMA * integral(env.magnitude), ax0 + np.angle(area)

    def to_dict(self):
        """The event as plain data (the envelope as its samples): what a ``.seq`` definition or a JSON holds."""
        d = {"t_s": self.t_s, "flip_deg": self.flip_deg, "label": self.label}
        for k in ("axis_deg", "duration_s", "offset_hz"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        if self.envelope is not None:
            d["envelope"] = {"b1_re": self.envelope.b1.real.tolist(), "b1_im": self.envelope.b1.imag.tolist(),
                             "dt": self.envelope.dt}
        return d

    @classmethod
    def from_dict(cls, d):
        """The inverse of :meth:`to_dict`: exactly its keys, an ``envelope`` as ``{b1_re, b1_im, dt}``. This is
        deserialisation of what dmipy-replay wrote (a ``.seq`` definition, a JSON), not an alternative spelling:
        an unknown key raises. :meth:`RFSchedule.from_dicts` reads a whole schedule."""
        unknown = set(d) - {"t_s", "flip_deg", "label", "axis_deg", "duration_s", "offset_hz", "envelope"}
        if unknown:
            raise ValueError(f"not an RFEvent.to_dict record: unknown keys {sorted(unknown)}")
        env = d.get("envelope")
        if env is not None:
            env = B1Pulse(np.asarray(env["b1_re"], float) + 1j * np.asarray(env["b1_im"], float), float(env["dt"]),
                          flip_deg=d.get("flip_deg"))
        return cls(t_s=d["t_s"], flip_deg=d.get("flip_deg"), label=d.get("label", ""), axis_deg=d.get("axis_deg", 0.0),
                   duration_s=d.get("duration_s", 0.0), offset_hz=d.get("offset_hz", 0.0), envelope=env)

    def _key(self):
        return (self.t_s, self.flip_deg, self.label, self.axis_deg, self.duration_s, self.offset_hz)

    def __eq__(self, other):
        if not isinstance(other, RFEvent) or self._key() != other._key():
            return False
        a, b = self.envelope, other.envelope
        return (a is None and b is None) or (a is not None and b is not None and a.dt == b.dt
                                              and np.array_equal(a.b1, b.b1))

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        extra = "".join(f", {k}={getattr(self, k):g}" for k in ("axis_deg", "duration_s", "offset_hz") if getattr(self, k))
        env = f", envelope=<B1Pulse {self.envelope.n}x{self.envelope.dt:g}s>" if self.envelope is not None else ""
        return f"RFEvent({self.t_s:g}, {self.flip_deg:g}, {self.label!r}{extra}{env})"


#: a labelled pulse is what its label says, whatever its flip -- a stimulated echo's store may be 60 degrees
_ROLE_OF_LABEL = {"Mz→Mxy": "excite", "excite": "excite", "excitation": "excite", "store": "store", "recall": "recall",
                  "refocus": "refocus", "refocusing": "refocus", "spoiled_read": "excite"}
_SPOILED_EXCITATION = "spoiled_excitation"
_SPOILED_READ = "spoiled_read"          # the measured excitation closing a VFA spoiled train
_LONGITUDINAL_PREPARATIONS = {"inversion", "saturation", _SPOILED_EXCITATION}
_STEADY_STATE = "bssfp"                  # every pulse of a balanced train
_KNOWN_LABELS = frozenset(_ROLE_OF_LABEL) | _LONGITUDINAL_PREPARATIONS | {_STEADY_STATE}


def role_of(event):
    """The coherence role an :class:`RFEvent`'s label declares -- ``'excite'``, ``'store'``, ``'recall'``,
    ``'refocus'`` -- or ``None`` when it declares none. A labelled pulse plays its role whatever its flip."""
    return _ROLE_OF_LABEL.get(event.label)


class RFSchedule(tuple):
    """The RF schedule of an acquisition: its :class:`RFEvent` objects in time order, valid by construction, and
    the one place anything is derived from them. Empty is a gradient echo (no pulse).

    Build it once and hold it -- ``ScannerSequence.rf`` is one -- and read
    what it derives: :meth:`coherence` (the transverse mask, mixing time, stimulated-echo state and echo
    times an ideal schedule implies), :meth:`transverse_gate` and :meth:`gate_integral` (the gate a phase
    accrues through, and its integral), :meth:`sign` (the spin-echo gate ``s(t)`` of RPK.md 6.6, the un-fold
    between the effective and the physical gradient), :attr:`refocus_time`, :attr:`mixing_time`,
    Nothing else re-derives these from a list of events. Anything that is not an
    ``RFEvent`` is refused; :meth:`to_dicts` / :meth:`from_dicts` are its serialised record.
    """
    __slots__ = ()

    def __new__(cls, events=()):
        if events is None:
            events = ()
        if isinstance(events, RFSchedule):
            return events
        evs = tuple(events)
        for e in evs:
            if not isinstance(e, RFEvent):
                raise TypeError(f"an RF event is an RFEvent, got {type(e).__name__}: build it as "
                                f"RFEvent(t_s, flip_deg, label, ...) -- or RFSchedule.from_dicts for serialised data")
        return super().__new__(cls, sorted(evs, key=lambda e: e.t_s))

    def __repr__(self):
        return "RFSchedule(" + ", ".join(repr(e) for e in self) + ")"

    def __getnewargs__(self):
        return (tuple(self),)

    @property
    def refocus_time(self):
        """The instant of the first refocusing pulse (the one a spin-echo gate flips at), or ``None``: a pulse
        labelled ``refocus`` whatever its flip (including an adiabatic passage), or
        an unlabelled 180."""
        for e in self:
            if role_of(e) == "refocus" or (not e.label and int(round(e.flip_deg)) == 180):
                return e.t_s
        return None

    @property
    def n_refocusing(self):
        """The number of refocusing pulses of the schedule: the pulses the coherence state machine reads as a
        refocus (a ``refocus`` label, or an unlabelled 180 while transverse). Excitation, store and recall are not
        counted."""
        return len(self.refocusing_times)

    @property
    def refocusing_times(self):
        """``(n,)`` the instants (s) of the schedule's refocusing pulses (:attr:`n_refocusing` of them), in time order."""
        return np.array([e.t_s for e, role in self._roles()[0] if role == "refocus"], np.float64)

    def sign(self, t_grid, tol=None):
        """The sign of the EFFECTIVE gradient over ``t_grid`` -- ``(len(t_grid),)`` of +-1: the spin-echo gate
        ``s(t)`` (RPK.md 6.6), and the one un-fold between the two gradients a sequence has (the PHYSICAL one a
        scanner plays, the EFFECTIVE one the phase integral walks). ``s`` is +-1 and its own inverse.

        A refocusing pulse inverts the accumulated phase, so ``s`` flips after it; a stimulated echo does the same
        across its storage/recall pair, so ``s`` flips at RECALL. It is a sign per sample, not a quadrature
        weight: :func:`dmipy_replay.replay._replay_kernel.gate_weights` reads a gate onto a path's block ends.

        A sample AT a pulse (``|t - t_s| <= tol``) is after it. ``tol`` absorbs the rounding of ``i * dt``
        against ``t_s`` and so is a small fraction of the grid step: by default ``min(1e-12 s, 1e-6 dt)`` with
        ``dt`` the smallest spacing of ``t_grid``, so a sample one step before a pulse is never taken for it
        however fine the grid (``1e-12`` s alone exceeds the step of a sub-picosecond grid). Grids of
        ``dt >= 1 us`` keep ``1e-12`` s. A single sample has no step: pass ``tol`` (``0`` for exact instants).
        """
        return self._sample_sign(t_grid, tol, refocusing=True)

    def _flipping(self, refocusing):
        """The events whose flip the spin-echo gate follows: a refocusing pulse (when ``refocusing``) and a recall."""
        for e in self:
            if e.label in _LONGITUDINAL_PREPARATIONS or e.label == _SPOILED_READ:
                continue     # a VFA train's pulses carry no gradient-sign meaning at any flip
            recall = e.label == 'recall'
            if recall or (refocusing and (abs(e.flip_deg - 180.0) < 20.0 or e.label == 'refocus')):
                yield e

    def _sample_sign(self, t_grid, tol, *, refocusing):
        t = np.asarray(t_grid, dtype=np.float64)
        tol = _grid_tol(t, tol)
        s = np.ones_like(t, dtype=np.float32)
        for e in self._flipping(refocusing):
            s[t >= e.t_s - tol] *= -1.0                          # a sample AT the pulse (to rounding) is after it
        return s

    def step_sign(self, t_grid, tol=None):
        """The effective-gradient gate of a grid of STEPS, ``(len(t_grid),)``: :meth:`sign` where a pulse falls on a
        sample, and where a REFOCUSING pulse falls between two samples the step that holds it counts the share of its
        time on each side (:func:`pulse_in_step`), so the gate's integral over the grid is exact for any number of
        samples -- a spin echo's static field refocuses completely on a grid of an odd number of steps, where the
        pulse at TE/2 lies in the middle of one. Sample ``k`` stands for the step ``[t_k, t_{k+1})``; the last sample,
        held over nothing, is read as :meth:`sign` reads it. A step that holds a pulse takes a value in (-1, 1)
        (0 for a pulse at its middle); a recall (a stored echo's phase, whose gate is the transverse one) keeps its
        sample, as does every sample not holding a refocusing pulse, so a free decay or any grid on which the pulses
        sit on samples is :meth:`sign` itself, byte for byte. Not its own inverse: to unfold a played gradient from an
        effective one at a sample, use :meth:`sign`."""
        t = np.asarray(t_grid, dtype=np.float64)
        tol = _grid_tol(t, tol)
        s = self._sample_sign(t, tol, refocusing=False)
        r = np.ones_like(t, dtype=np.float32)
        held: dict[int, list[float]] = {}                        # step -> the instants of the refocusing pulses in it
        for e in self._flipping(True):
            if e.label == 'recall':
                continue
            r[t >= e.t_s - tol] *= -1.0
            hit = pulse_in_step(t, e.t_s, tol)
            if hit is not None:
                held.setdefault(hit[0], []).append(hit[1])
        for k, times in held.items():
            # the sign over the step is the one at its start, flipped at each instant in it: its mean is exact
            edges = [0.0] + sorted(times) + [1.0]
            mean = sum((-1.0) ** i * (b - a) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])))
            r[k] = np.float32(float(r[k]) * mean)
        return s * r

    def _roles(self):
        """The coherence state machine of the schedule, grid-free: ``(roles, TM, stores, echo_times)`` with
        ``roles`` the ``(event, role)`` of every pulse that changes the coherence, in time order (``'excite'`` /
        ``'recall'`` make the magnetisation transverse, ``'store'`` puts it along B0, ``'refocus'`` inverts it)."""
        transverse = False
        t_ref = None
        stored_from = None
        TM = 0.0
        stores = 0
        echoes = []
        roles = []
        for i, e in enumerate(self):
            if e.label in _LONGITUDINAL_PREPARATIONS:
                continue
            t = e.t_s
            role = role_of(e)
            if role is None:                                    # unlabelled: infer from the flip and the state
                flip = int(round(e.flip_deg))
                if flip == 90:
                    role = "store" if transverse else ("recall" if stored_from is not None else "excite")
                elif flip == 180 and transverse and t_ref is not None:
                    role = "refocus"
            if role in ("excite", "recall") and not transverse:
                transverse = True
                if role == "recall" and stored_from is not None:
                    TM += t - stored_from
                    # Recall reverses the phase slope after the interval spent in storage.
                    t_ref = t + (stored_from - t_ref) if t_ref is not None else t
                    stored_from = None
                else:
                    t_ref = t
                roles.append((e, role))
            elif role == "store" and transverse:
                transverse = False
                stored_from = t
                stores += 1
                roles.append((e, "store"))
            elif role == "refocus" and transverse and t_ref is not None:
                # Always carry the new zero-phase reference, even if it is virtual.
                t_ref = 2.0 * t - t_ref
                next_t = self[i + 1].t_s if i + 1 < len(self) else np.inf
                atol = 8.0 * np.finfo(float).eps * max(abs(t), abs(t_ref))
                if t - atol <= t_ref < next_t - atol:
                    echoes.append(max(t, t_ref))
                roles.append((e, "refocus"))
        return roles, TM, stores, echoes

    def refuse_unknown_roles(self):
        """Raise ``rf_role_unknown`` for a pulse whose role in the sequence is not stated: a label this module does
        not know, or no label and a flip other than 90 or 180 degrees. Whether the gradient leaves a net winding across
        the voxel follows from the roles, so a guessed role is a guessed signal."""
        for e in self:
            if e.flip_deg == 0.0 or e.label in _KNOWN_LABELS:
                continue
            if e.label:
                what = f"has the unknown label {e.label!r}"
            elif int(round(e.flip_deg)) not in (90, 180):
                what = "has no label, and only 90 and 180 degrees are read without one"
            else:
                continue
            raise ValueError(f"rf_role_unknown: the {e.flip_deg:g} degree pulse at {e.t_s * 1e3:g} ms {what}. State its role as "
                             "RFEvent(t_s, flip_deg, label). Known are 'Mz→Mxy', 'excite' and 'excitation' (an excitation, also "
                             "every pulse of a steady-state train), 'refocus' and 'refocusing', 'store', 'recall', "
                             "'inversion', 'saturation', and the builders' own 'spoiled_excitation', 'spoiled_read' and 'bssfp'")

    @property
    def splitting_pulse(self):
        """The first pulse the coherence bookkeeping cannot follow, such as a second excitation while the magnetisation is
        transverse, or ``None`` where the readout is one coherence pathway."""
        followed = {id(e) for e, _ in self._roles()[0]}
        for e in self:
            if id(e) not in followed and e.flip_deg != 0.0 and e.label not in _LONGITUDINAL_PREPARATIONS:
                return e
        return None

    def refuse_pathway_sum(self):
        """Raise for a schedule whose readout is not the one coherence pathway a phase integral follows: ``rf_role_unknown``
        (:meth:`refuse_unknown_roles`), or ``rf_pathway_sum`` for a :attr:`splitting_pulse`."""
        self.refuse_unknown_roles()
        e = self.splitting_pulse
        if e is not None:
            raise ValueError(f"rf_pathway_sum: the {e.flip_deg:g} degree pulse {e.label!r} at {e.t_s * 1e3:g} ms splits the "
                             "magnetisation, so the readout is a sum over coherence pathways and not one phase per walker. "
                             "Use replay_bloch, which plays every pulse")

    def transverse_gate(self, n_t, dt):
        """The transverse gate of the schedule's PHASE on an ``n_t``-sample grid of ``dt``: 1 while the
        magnetisation is transverse, 0 while it is stored along B0, every pulse acting at its centre ``t_s`` (the
        sample nearest it). Binary for finite pulses too: a field is on through a pulse, and to first order a
        symmetric pulse turns an off-resonance's phase as an instantaneous one at its centre does (which is why a
        finite schedule's echo times are counted from the pulse centres). The transverse FRACTION across a
        finite pulse, which :meth:`coherence` profiles, says which relaxation acts there and is not the weight of
        a phase: on a grid that starts at the excitation's centre it leaves a spin echo's static field
        unrefocused by the half-excitation the grid truncates. Empty is a gradient echo, transverse throughout."""
        n_t = int(n_t); dt = float(dt)
        if len(self) == 0:                                  # no pulses declared: the gradient is read as it stands
            return np.ones(n_t, dtype=bool)
        chi = np.zeros(n_t, dtype=bool)
        transverse, i_prev = False, 0
        for e, role in self._roles()[0]:
            i = int(np.clip(int(round(e.t_s / dt)), 0, n_t))
            chi[i_prev:i] = transverse
            transverse, i_prev = role != "store", i
        chi[i_prev:] = transverse
        return chi

    def gate_integral(self, T):
        """``int_0^T s(t) chi(t) dt`` (s), EXACT in the pulse instants: the effective gate of
        :meth:`transverse_gate` times :meth:`sign` integrated with every pulse at its ``t_s`` rather than at a
        sample -- the phase per unit angular frequency a uniform off-resonance accrues to ``T``. Zero for a spin
        echo read at ``2 t_180`` and for a stimulated echo with equal transverse periods (its mixing time
        stored), ``T`` for a gradient echo."""
        T = float(T)
        if len(self) == 0:
            return T
        switches = [(e.t_s, role != "store") for e, role in self._roles()[0]]
        edges = sorted({0.0, T} | {min(max(float(e.t_s), 0.0), T) for e in self})
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            mid = 0.5 * (a + b)
            on = False
            for t_s, state in switches:
                if t_s <= mid:
                    on = state
            if on:
                total += float(self.sign(np.array([mid]), tol=0.0)[0]) * (b - a)
        return total

    def coherence(self, n_t, dt):
        """Coherence bookkeeping of the schedule on an ``n_t``-sample grid of ``dt``.

        Returns ``(chi_perp, TM, stimulated_echo, echo_times)``: the transverse-coherence mask, the total
        longitudinal-storage time (``None`` when there is none), whether the readout is a stimulated echo (a
        store / recall pair), and the echo times of the refocusing pulses. Magnetisation starts along B0; a 90
        excites it, a 90 while transverse stores it along B0, the next 90 recalls it; a 180 while transverse
        refocuses. The new zero-phase reference is ``2 t_180 - t_ref`` even if it lies outside the interval
        from this pulse to the next. An echo only forms when that reference lies in the interval.
        A labelled pulse plays the role its label says whatever its flip (a stimulated echo's store may be 60
        degrees); an unlabelled one is inferred from its flip, and other flips are not tracked. Each transition
        happens at the pulse's instant ``t_s``.

        For a hard pulse the mask is binary. Over a FINITE pulse's window it is the transverse fraction of the
        pathway, averaged over the ensemble's azimuth: an excitation or a recall tips z into the plane as
        ``sin^2(theta)``, a store tips the plane onto z as ``cos^2(theta)``, with ``theta`` running 0 to pi/2
        across the pulse; a 180 keeps the component along B1 transverse and swings the perpendicular one through
        z, ``1/2 + cos^2(theta)/2`` with ``theta`` 0 to pi -- a quarter of the pulse spent longitudinal in all,
        the ensemble mean of dmipy-sim's ``replay.trajectories.finite_180_longitudinal_dwell``. The mask is
        then float; a schedule of hard pulses keeps the binary one. It weighs relaxation; a phase accrues through
        :meth:`transverse_gate`.
        """
        n_t = int(n_t); dt = float(dt)
        chi = self.transverse_gate(n_t, dt)
        roles, TM, stores, echoes = self._roles()
        finite = [(e, role) for e, role in roles if e.duration_s > 0.0]
        if finite:
            chi = chi.astype(np.float64)
            tg = np.arange(n_t) * dt
            for e, role in finite:
                t0, t1 = e.window
                inside = (tg >= t0 - 1e-12) & (tg <= t1 + 1e-12)
                frac = np.clip((tg[inside] - t0) / e.duration_s, 0.0, 1.0)
                if role in ("excite", "recall"):
                    chi[inside] = np.sin(0.5 * np.pi * frac) ** 2
                elif role == "store":
                    chi[inside] = np.cos(0.5 * np.pi * frac) ** 2
                else:                                           # refocus
                    chi[inside] = 0.5 + 0.5 * np.cos(np.pi * frac) ** 2
        return chi, (TM if TM > 0.0 else None), stores > 0, echoes

    @property
    def mixing_time(self):
        """``(TM, stimulated_echo)`` from the pulses alone: a stimulated echo is defined by a store / recall pair,
        so the mixing time is their gap -- by label where the schedule is labelled, else by the flip pattern
        (three 90s: TM between the second and third). A 90/180 spin echo is ``(None, False)``."""
        by_label = {e.label.lower(): e for e in self}
        if 'store' in by_label and 'recall' in by_label:
            return by_label['recall'].t_s - by_label['store'].t_s, True
        nineties = [e for e in self if abs(e.flip_deg - 90.0) < 1e-3]
        if len(nineties) >= 3:
            return nineties[2].t_s - nineties[1].t_s, True
        return None, False

    def shifted(self, dt_s):
        """The same pulses ``dt_s`` later."""
        from dataclasses import replace
        return RFSchedule(replace(e, t_s=e.t_s + float(dt_s)) for e in self)

    def to_dicts(self):
        """The schedule as plain records (:meth:`RFEvent.to_dict` each): a ``.seq`` definition, a JSON."""
        return [e.to_dict() for e in self]

    @classmethod
    def from_dicts(cls, records):
        """The inverse of :meth:`to_dicts`; each record through :meth:`RFEvent.from_dict`, strictly."""
        return cls(RFEvent.from_dict(d) for d in (records or ()))
