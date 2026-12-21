"""The pose expansion of a replay pack: its response over every pose of its substrate, for an acquisition, as SO(3)
coefficients (RPH.md 6) that a voxel's orientation distribution contracts against.

:class:`PoseResponse` holds an expansion; :func:`pose_responses` builds them for a batch of acquisitions on a pack (what
:meth:`ReplayPack.pose_response <dmipy_replay.replay.replay.ReplayPack.pose_response>` and
:meth:`~dmipy_replay.replay.replay.ReplayPack.pose_responses` call), by the closed form -- the per-walker Rayleigh
expansion, with the field factor's and a magnet's own gradient's couplings -- or by the quadrature; the functions
named ``_*`` taking ``pack`` are its parts. :func:`analytic_pose_response` expands a closed form with an axis the same
way. The device kernels are :mod:`~dmipy_replay.replay.pose_device`'s.

Every route runs on ``backend="numpy"`` unless JAX or torch is stated; scipy (the ``pose`` extra) is imported where a
route needs it, and the CPU thread cap (:func:`dmipy_replay.cap_cpu_threads`) is applied when an expansion runs.
"""
import numpy as np

from dmipy_analytic import harmonics

from . import so3 as _r_so3
from .phases import Phases, current
from .replay import _compile_continuous, _path_field_channels, _stored_channel

__all__ = ["PoseResponse", "pose_responses", "analytic_pose_response"]


class PoseResponse:
    """A pack's response over every pose of its substrate, for one acquisition, as SO(3) coefficients.

    The pose of a substrate is a rotation, so the response of one measurement is a function on SO(3), and this
    holds its expansion in the real Wigner basis (:mod:`dmipy_replay.replay.so3`). Two bands are involved and they
    are not the same:

    * the band this was **projected** at, ``(lmax, nmax)``, which follows the response's own sharpness -- the
      accumulated phase amplitude :attr:`phase_amplitude`, in radians. It sets what had to be sampled, since a
      rule that resolves only the retained band folds everything above it into the coefficients kept.
    * the band a composition **retains**, which follows the orientation distribution: composing is an inner
      product, so a distribution has no reach above its own order and none at all outside ``n = 0`` when it
      leaves the substrate's azimuth unstated. :meth:`compose` restricts to that band, exactly.

    ``misfit`` is the worst case, over rotations off the projection's own grid, of what the expansion could not
    reproduce -- in signal units, to be read against the pack's Monte-Carlo floor. A worst case rather than a
    spread, because a composition is exposed to individual poses and a spread bounds nothing.
    """

    def __init__(self, coeffs, lmax, nmax, misfit, floor, phase_amplitude, n_samples, *, uncertified=None):
        self.coeffs = np.asarray(coeffs)
        self.lmax, self.nmax = int(lmax), int(nmax)
        self.misfit = np.asarray(misfit, float)
        self.floor, self.n_samples = float(floor), int(n_samples)
        self.phase_amplitude = float(phase_amplitude)
        self.uncertified = uncertified
        self.route = "quadrature" if n_samples > 0 else "closed"      # which route built it (#197)
        self.n_bodies = None                                          # distinct waveforms contracted (closed form)
        self.field_lmax = 0

    @property
    def n_meas(self):
        return self.coeffs.shape[0]

    def save(self, path):
        """Write the expansion as one ``.npz``: what a cache keeps between two replays of the same pack under the
        same acquisition and knobs."""
        advisory = {} if self.uncertified is None else {"uncertified": self.uncertified}
        np.savez(str(path), coeffs=self.coeffs, lmax=self.lmax, nmax=self.nmax, misfit=self.misfit, floor=self.floor,
                 phase_amplitude=self.phase_amplitude, n_samples=self.n_samples, route=self.route,
                 n_bodies=-1 if self.n_bodies is None else int(self.n_bodies), field_lmax=int(self.field_lmax), **advisory)

    @classmethod
    def load(cls, path):
        with np.load(str(path), allow_pickle=False) as z:
            out = cls(z["coeffs"], int(z["lmax"]), int(z["nmax"]), z["misfit"], float(z["floor"]),
                      float(z["phase_amplitude"]), int(z["n_samples"]),
                      uncertified=str(z["uncertified"]) if "uncertified" in z.files else None)
            out.route = str(z["route"]); nb = int(z["n_bodies"]); out.n_bodies = None if nb < 0 else nb
            out.field_lmax = int(z["field_lmax"]) if "field_lmax" in z.files else 0   # a cache written before the field tier
        return out

    @property
    def asymmetry(self):
        """The share of the response's energy that depends on the substrate's own azimuth.

        Zero for an axially symmetric substrate, and the reason a pose has to be a rotation rather than an axis
        when it is not: an axis-only representation cannot carry that share, and a rule that samples over
        directions alone folds it into the ``n = 0`` coefficients a composition does use.
        """
        from . import so3
        num = den = 0.0
        for c in self.coeffs:
            _per_l, per_n = so3.energy(c, self.lmax, self.nmax)
            num += float(per_n[1:].sum())
            den += float(per_n.sum())
        return num / max(den, 1e-300)

    def retained(self, lmax, nmax):
        """The coefficients a distribution of this band reaches: ``(n_meas, n_features)``.

        Dropping the rest is lossless, not an approximation -- the distribution has no coefficients there to
        multiply. For an ODF of order 8 this is 45 numbers per measurement out of the 969 an unrestricted
        expansion carries, which is what makes a per-voxel composition a short dot product.
        """
        from .so3 import truncate_coeffs
        return truncate_coeffs(self.coeffs, self.lmax, self.nmax, lmax, nmax)

    def compose(self, distribution):
        """``(n_meas,)`` complex: the signal of a voxel holding this distribution of poses."""
        from .so3 import Distribution
        if not isinstance(distribution, Distribution):
            raise TypeError("compose takes a dmipy_replay.replay.so3.Distribution (Distribution.pose / axis / "
                            "axis_density / watson / bingham / uniform), so that what the coefficients mean is "
                            "carried with them")
        from .so3 import truncate_coeffs
        # both sides come down to the band they share. Dropping the distribution's higher terms is safe for the
        # same reason dropping the response's is: the response was certified to reproduce itself at its own
        # band, so it has nothing above it for those terms to multiply.
        keep_l = min(distribution.lmax, self.lmax)
        keep_n = min(distribution.nmax, self.nmax)
        f = distribution.coeffs
        if (distribution.lmax, distribution.nmax) != (keep_l, keep_n):
            f = truncate_coeffs(f, distribution.lmax, distribution.nmax, keep_l, keep_n)
        return self.retained(keep_l, keep_n) @ f

    def at(self, R):
        """``(n_meas,)`` complex: the response at one stated pose, evaluated from the expansion.

        A single pose is a distribution of unbounded band, so this reads the whole expansion, and it is the one
        case whose accuracy is the pointwise :attr:`misfit`. When one pose is all that is wanted,
        :meth:`ReplayPack.replay` with ``orientation=R`` answers it exactly and costs nothing to certify.
        """
        from .so3 import so3_design
        A = so3_design(self.lmax, np.asarray(R, np.float64).reshape(1, 3, 3), self.nmax)
        return self.coeffs @ A[0]


def pose_responses(pack, waveforms, *, tissue=None, scanner=None, pose=None, compartment=None,
                   method="auto", keep=None, cache=None, backend="numpy", device=None):
    """:meth:`ReplayPack.pose_responses <dmipy_replay.replay.replay.ReplayPack.pose_responses>` of ``pack``: one
    :class:`PoseResponse` per acquisition of ``waveforms``, in order; the closed form takes the single-direction
    acquisitions that share a gate together (:func:`_pose_coeffs_closed_many`), the others take the quadrature
    (:func:`_pose_coeffs`) one by one."""
    from .._blas import cap_cpu_threads
    if backend not in ("numpy", "jax", "torch"):
        raise ValueError(f"backend is 'numpy', 'jax' or 'torch', got {backend!r}")
    kernels = backend if backend != "torch" else ("torch" if device is None else f"torch:{device}")
    cap_cpu_threads()
    view = pack._at_tissue(tissue)
    if view is not pack:
        return view.pose_responses(waveforms, tissue=tissue, scanner=scanner, pose=pose, compartment=compartment,
                                   method=method, keep=keep, cache=cache, backend=backend, device=device)
    waveforms = list(waveforms)
    from ..phantom.partition import pose_rotation
    R_s = pose_rotation(pose)
    if R_s is not None:                                       # the acquisition in the specimen frame: what the
        from dmipy_replay.acquisition.waveforms import rotate_waveform  # expansion reads, in P and from the waveform itself
        waveforms = [rotate_waveform(wf, R_s.T) for wf in waveforms]
    if method not in ("auto", "closed", "quadrature"):
        raise ValueError("method is 'auto', 'closed' (the per-walker Rayleigh expansion) or 'quadrature'")
    with Phases("pose_response", params=dict(id=pack.id, n_acq=len(waveforms), n_meas=int(waveforms[0].n_meas), method=method,
                                    keep=(None if keep is None else [None if k is None else int(k) for k in keep]))):
        uncertified = pack.meta.get("uncertified")
        Ps, paths, out = [], [], [None] * len(waveforms)
        for c, wf in enumerate(waveforms):
            P = pack._prepare(wf, tissue=tissue, scanner=scanner, orientation=None, compartment=compartment,
                              bound_route="pose_responses")
            if R_s is not None:
                P["b0_dir"] = tuple(R_s.T @ np.array([0.0, 0.0, 1.0]))   # the bore's field, seen from the specimen
            path = None
            if cache is not None and cache is not False:
                path = _pose_cache_path(pack, cache, P, wf, method, keep)
                if path.exists():
                    out[c] = PoseResponse.load(path)
                    out[c].uncertified = uncertified
            Ps.append(P); paths.append(path)
        todo = [c for c in range(len(waveforms)) if out[c] is None]
        if todo and method != "quadrature":
            closed = _pose_coeffs_closed_many(pack, [Ps[c] for c in todo], [waveforms[c] for c in todo], keep=keep,
                                                   device=kernels)
            for c, resp in zip(todo, closed):
                if resp is None and method == "closed":
                    raise ValueError("the closed-form pose expansion needs a single-direction encoding on every measurement: "
                                     "this acquisition has a b-tensor or multi-axis waveform, so use method='quadrature'")
                out[c] = resp
        for c in todo:
            if out[c] is None:
                out[c] = _pose_coeffs(pack, Ps[c], waveforms[c], keep=keep)
            out[c].uncertified = uncertified
            P = Ps[c]
            if np.any(P["voxel"] != 1.0):
                # an unbalanced encoding: the voxel's factor scales each measurement's expansion, and its misfit with
                # it. The pose does not enter -- k . r_v is the same dot product in the lab and in the substrate.
                f = P["voxel"]
                out[c].coeffs = out[c].coeffs * f[:, None]
                m = np.asarray(out[c].misfit, float)
                out[c].misfit = m * np.abs(f) if m.shape == f.shape else m * float(np.abs(f).max())
            if paths[c] is not None:
                paths[c].parent.mkdir(parents=True, exist_ok=True)
                out[c].save(paths[c])
        return out


def _pose_cache_path(pack, cache, P, waveform, method, keep):
    """``<dir>/<key>.npz`` with the key over everything the expansion depends on."""
    import hashlib, os
    from pathlib import Path
    if cache is True:
        root = Path(os.environ.get("DMIPY_REPLAY_CACHE") or (Path.home() / ".cache" / "dmipy-replay")) / "pose"
    else:
        root = Path(cache)
    h = hashlib.sha256()
    h.update(pack.digest.encode())
    h.update(np.ascontiguousarray(P["G_eff_wf"], np.float64).tobytes())  # the acquisition on its own grid
    h.update(np.float64(P["dt_wf"]).tobytes())
    h.update(np.ascontiguousarray(P["ew"], np.float64).tobytes())        # the weights with every tissue knob applied
    h.update(np.ascontiguousarray(pack.substrate_frame).tobytes())
    gate = waveform.effective_gate if waveform.gate is None else waveform.gate   # what the field accrues through
    h.update(np.ascontiguousarray(gate, np.float32).tobytes())
    h.update(repr((float(P["norm"]), P["B0"], tuple(np.round(np.asarray(P["b0_dir"], float), 12)), P["chi_iso"],
                   P["chi_aniso"], method, None if keep is None else tuple(keep),
                   tuple(np.round(np.asarray(P["voxel"], float), 12)))).encode())
    return root / (h.hexdigest() + ".npz")


def _pose_coeffs_closed_many(pack, Ps, waveforms, keep=None, tol=1e-8, l_cap=64, direction_tol=None, device="numpy"):
    """The pose expansion in closed form (#197) for a batch of acquisitions on this pack -- the encoding classes
    of a machine pass, or one class per voxel -- in ONE pass over the walkers: every acquisition's waveform
    groups lie along one group axis, so the vectors, the Bessel values, the vector harmonics and the products
    against the field factor run once for all of them, in chunks of groups, and the lab-side assembly is per
    acquisition. The field factor is one per pass: the acquisitions of a pass share the inputs of the field factor
    (:func:`_field_factor_inputs`: the gate the field accrues through, the field and the tissue's chi), and a
    batch whose acquisitions do not is expanded in one pass per distinct factor. Returns one
    :class:`PoseResponse` per acquisition, ``None`` where an acquisition is not single-direction
    (dmrai-lab/dmipy-sim#449).

    waves in the rotated vector of each walker, and a plane wave's harmonics are the Rayleigh expansion.
    
    Measurement ``i`` plays ``G_i(t) = g_i s_i(t)``; walker ``w``'s phase at pose ``R`` is ``kappa g^ . R m^``
    with ``m_w = gamma sum_t s_i(t) r_w(t) dt`` (the vector, in the canonical frame) and ``kappa = |g||m|``. Then
    
        exp(i kappa g^.R m^) = 4 pi sum_l i^l j_l(kappa) sum_m Y_lm(g^) sum_n M^l(R)[m, n] Y_ln(m^)
    
    so in the basis ``sqrt(2l+1) M^l(R)[m, n]`` the ``(l, m, n)`` coefficient of the ensemble is
    
        c^l_mn = 4 pi i^l / sqrt(2l+1) * Y_lm(g^_i) * sum_w ew_w j_l(kappa_w) Y_ln(m^_w) / norm
    
    -- one contraction over walkers per order, no rotation ever evaluated. ``j_l(kappa)`` dies above
    ``l ~ kappa``, so the band is the largest phase amplitude and nothing is chosen: orders are added until
    their weighted Bessel tail is below ``tol``. ``keep`` restrains the band as before: an ODF or peaks
    composition keeps ``n = 0`` only, which here is the Legendre polynomial of the vector's angle to the
    substrate axis and never a roll quadrature.
    
    **The field.** The susceptibility phase of a walker is ``a_w + u^T A_w u`` in the field direction
    ``u = R^T b`` (:func:`_field_quadratic`), a function on the sphere whose harmonics ``a_l'm'`` are read
    off a product quadrature exact to its own band (the band follows the phase amplitude ``|A_w|``, orders
    added until the energy above them is below ``tol``). The response is then the product of two expansions,
    contracted with the real coupling tables (:func:`so3.coupling`) on the lab index (``Y_lm(g^)`` with
    ``Y_l'n'(b^)``) and on the body index (``j_l Y_ln(m^)`` with ``a_l'm'``); no ``g x B0`` frame exists.
    Returns None when a measurement is not single-direction (a b-tensor encoding): that takes the quadrature.

    **Nearly one direction.** A measurement whose waveform is one direction up to a residual -- a machine's
    Maxwell gradient through the ramps of a trapezoid, which goes as the square of the ramp where the encoding
    goes as the ramp -- is expanded on its principal direction when the residual's phase, contracted on every
    walker exactly as the vectors are and bounded over every pose, moves the ensemble's signal by at most
    ``direction_tol`` (default a tenth of the ensemble's floor ``1 / sqrt(n_w)``): since ``|exp(i a) - exp(i b)|
    <= |a - b|``, the walkers' bounds weighted as the signal weighs them bound it, and that is added to the
    measurement's misfit. Beyond it the acquisition takes the quadrature.

    **A magnet's own gradient.** An acquisition played in a magnet with its own gradient ``g0`` (through
    every pulse and dead time) plays two directions with two time courses; ``g0`` through the effective gate
    is taken out of the encoding before the direction is judged, and enters as a second plane-wave factor in
    the walkers' background vectors (:func:`_closed_with_background`, dmrai-lab/dmipy-sim#565).

    **Where it runs.** ``device`` is the kernels' word (:func:`pose_device.route`): ``"auto"`` the JAX device
    when it is a GPU, else numpy; ``"torch"`` / ``"torch:<device>"`` torch (dmrai-lab/dmipy-sim#603), which keeps
    the walkers' vectors, their directions and the bodies on its device, takes every route the host takes (the
    shell series where the host takes it, so the misfit is the host's), and returns only what the lab side reads.
    """
    from . import so3
    from dmipy_replay.replay.compression import read_position_coeffs
    from .pose_device import bessel_tails, host_bodies, route, spherical_jn_all as _jn_all
    kind, t_dev = route(device)
    n_acq = len(Ps)
    backgrounds = [_background_of(wf) for wf in waveforms]
    # one pass per (kind, field factor): a batch that mixes acquisitions with and without a magnet's gradient, or
    # acquisitions whose field accrues through different gates, takes one pass per kind and factor, so every
    # acquisition is the same numbers whichever batch it is expanded in (dmrai-lab/dmipy-sim#575)
    kinds = [(backgrounds[c] is not None, _field_factor_inputs(Ps[c], waveforms[c])) for c in range(n_acq)]
    passes = list(dict.fromkeys(kinds))
    if len(passes) > 1:
        out = [None] * n_acq
        for one in passes:
            sub = [c for c in range(n_acq) if kinds[c] == one]
            got = _pose_coeffs_closed_many(pack, [Ps[c] for c in sub], [waveforms[c] for c in sub], keep=keep, tol=tol,
                                                l_cap=l_cap, direction_tol=direction_tol, device=device)
            for c, r in zip(sub, got):
                out[c] = r
        return out
    P0 = Ps[0]
    dt, ew, norm = P0["dt"], P0["pathway"] * P0["ew"], P0["norm"]
    n_w = ew.shape[0]
    field = _field_quadratic(pack, P0, waveforms[0]) if P0["B0"] is not None else None   # (a_w, A_w) or None
    run = current()
    _ph = (lambda name, **f: run.phase(name, **f)) if run is not None else (lambda name, **f: None)
    _ph("moments", n_acq=int(n_acq), n_w=int(n_w))
    # every acquisition's directions and grouped profiles; an acquisition with a multi-axis measurement is left out
    per = []
    gates = []                                                                 # the distinct gates a background accrues through
    for P, wf, bg in zip(Ps, waveforms, backgrounds):
        # every course on the waveform's own grid: the projection onto the bands reads it there exactly
        if bg is None:
            G_wf = np.asarray(P["G_eff_wf"], np.float64)
        else:
            # the magnet's own gradient leaves the encoding: g0 through the effective gate is the second plane wave
            g0, gate = bg
            G_wf = P["G_eff_wf"] - g0[:, None, :] * gate[None, :, None]
        G = G_wf
        if bg is not None:
            key = (gate.tobytes(), float(P["dt_wf"]))
            gate_id = next((j for j, gk in enumerate(gates) if gk[0] == key), None)
            if gate_id is None:
                gate_id = len(gates); gates.append((key, gate, float(P["dt_wf"])))
        n_meas = G.shape[0]
        g_hat = np.zeros((n_meas, 3)); s_wave = np.zeros((n_meas, G.shape[1])); zero = np.zeros(n_meas, bool)
        for i in range(n_meas):
            Gi = G[i]
            if not np.any(Gi) or (bg is not None and np.abs(Gi).max() <= 1e-6 * np.linalg.norm(g0[i])):
                g_hat[i] = (0.0, 0.0, 1.0)                                     # a b = 0 row: no phase at any pose
                s_wave[i] = 0.0                                                # (beside the background, to its rounding)
                zero[i] = True
                continue
            _u, sv, vt = np.linalg.svd(Gi, full_matrices=False)
            g, sw = vt[0], Gi @ vt[0]
            lead = int(np.flatnonzero(np.abs(sw) > 1e-6 * np.abs(sw).max())[0])
            if sw[lead] < 0:                       # one spelling of (direction, waveform): the first lobe positive
                g, sw = -g, -sw
            g_hat[i] = g; s_wave[i] = sw
        # the body of a coefficient depends on the waveform's shape and amplitude only, never on its direction:
        # measurements that play the same s_i(t) -- a shell -- share one body, and their directions enter as
        # harmonics afterwards. Group by the played waveform, exactly, and contract once per group.
        if bg is None:
            group, first = _group_waveforms(s_wave, rtol=1e-5)               # float32 G: 1e-5 is the same waveform
            extra = {}
        else:
            # a body is also its background's magnitude (the background's Bessel factor is per walker): |g0| is
            # one more column of what is grouped, in the same unit as the waveform
            beta = np.linalg.norm(g0, axis=1)
            group, first = _group_waveforms(np.concatenate([s_wave, beta[:, None]], axis=1), rtol=1e-5)
            extra = dict(g0=g0, beta=beta, gate_id=gate_id, s_first=s_wave[first], gate=gate)
        # what the expansion plays for each row is its group's waveform along the row's own direction (and, with a
        # magnet's gradient, the group's |g0| along the row's own g0 direction); whatever the row plays beyond that
        # -- its part off its principal direction, its difference from its group's waveform within the grouping's
        # tolerance, a b = 0 row's rounding about zero -- is its residual, bounded below (#617)
        ref = first[group]
        played = np.where(zero[:, None], 0.0, s_wave[ref])[:, :, None] * g_hat[:, None, :]
        off = np.any(G != played, axis=(1, 2))
        if bg is not None:
            off |= beta != beta[ref]
        residual = np.flatnonzero(off)
        per.append(dict(P=P, G=G, G_wf=G_wf, g_hat=g_hat, group=group, first=first, n_meas=n_meas, ref=ref, zero=zero,
                        residual=residual, bound=np.zeros(n_meas), **extra))
    limit = (0.1 / np.sqrt(n_w)) if direction_tol is None else float(direction_tol)
    _residual_bounds(pack, per, P0, dt, n_w, ew, norm, device=device)
    for c, q in enumerate(per):
        if q is not None and q["residual"].size and float(q["bound"].max()) > limit:
            per[c] = None                                                      # not one direction to the bound: quadrature
    live = [c for c in range(n_acq) if per[c] is not None]
    if not live:
        return [None] * n_acq
    g_off, n_grp = {}, 0                                                      # every live acquisition's groups on one axis
    for c in live:
        g_off[c] = n_grp; n_grp += len(per[c]["first"])
    e = np.eye(3)
    n_gates = len(gates)
    if kind == "torch":
        import torch
        m = torch.zeros((n_w, n_grp + n_gates, 3), dtype=torch.float64, device=t_dev)
    else:
        m = np.zeros((n_w, n_grp + n_gates, 3))
    for seg, t0, T_s in P0["windows"]:                                     # the windows' vectors sum (RPK.md 4.3)
        C = read_position_coeffs(seg.arrays, dtype=np.float64).reshape(n_w, -1)
        if kind == "torch":
            C = torch.as_tensor(np.require(C, requirements="W"), device=t_dev)
        # every group's profile and every background's gate projected on its own grid, as one axis: axis b of the
        # vectors reads its own coefficients against it, m_w[b] = gamma int s(t) r_w(t)_b dt
        W1 = np.zeros((seg.K + 2, n_grp + n_gates))
        for c in live:
            q = per[c]
            prof = np.einsum("mtc,mc->mt", q["G_wf"][q["first"]], q["g_hat"][q["first"]])
            W1[:, g_off[c]:g_off[c] + len(q["first"])] = _compile_continuous(prof[:, :, None], q["P"]["dt_wf"], seg.K, T_s, t0)
        for j, (_key, gate, dt_g) in enumerate(gates):
            W1[:, n_grp + j] = _compile_continuous(gate[None, :, None], dt_g, seg.K, T_s, t0)[:, 0]
        if kind == "torch":
            W1 = torch.as_tensor(W1, device=t_dev)
        for b_ in range(3):
            m[:, :, b_] += C[:, b_::3] @ W1
    if kind == "torch":
        del C
        m = m @ torch.as_tensor(pack.substrate_frame, device=t_dev)       # stored -> canonical: F^T m, per walker
        n_bg = m[:, n_grp:, :].cpu().numpy()                               # (n_w, n_gates, 3): the background vectors
        m = m[:, :n_grp, :]
        kappa = torch.linalg.vector_norm(m, dim=2)                         # (n_w, n_grp), radians
        m_hat = m / torch.where(kappa > 0, kappa, torch.ones_like(kappa))[:, :, None]
        m_hat[kappa == 0] = torch.tensor([0.0, 0.0, 1.0], dtype=m.dtype, device=t_dev)
        del m
    else:
        m = m @ pack.substrate_frame                                       # stored -> canonical: F^T m, per walker
        n_bg = m[:, n_grp:, :]                                             # (n_w, n_gates, 3): the background vectors
        m = m[:, :n_grp, :]
        kappa = np.linalg.norm(m, axis=2)                                  # (n_w, n_grp), radians
        safe = np.where(kappa > 0, kappa, 1.0)
        m_hat = m / safe[:, :, None]
        m_hat[kappa == 0] = (0.0, 0.0, 1.0)
    w = np.asarray(ew, np.float64) / float(norm)
    # the band: orders until the weighted Bessel tail is below tol for the worst group, every order from one
    # downward recurrence
    k_max = float(kappa.max()) if n_w * n_grp else 0.0
    _ph("bessel", n_grp=int(n_grp), phase_amplitude=k_max)
    L = int(np.ceil(k_max)) + 2
    # the weighted Bessel magnitudes per order and group, from the device it can use: the values themselves
    # stay where the bodies are formed (pose_device.field_bodies); only these sums come back
    T_ab = bessel_tails(kappa, w, min(l_cap, L + 12), device=device)        # (L_hi+1, n_grp)
    while L < l_cap:
        if L + 1 >= T_ab.shape[0]:
            T_ab = bessel_tails(kappa, w, min(l_cap, T_ab.shape[0] + 12), device=device)
        tail = (2 * (L + 1) + 1) * T_ab[L + 1].max()
        if tail < tol:
            break
        L += 1
    # the field factor's harmonics per walker, and the band the product reaches
    if field is None:
        L_f, F_sh = 0, None
    else:
        _ph("field")
        F_sh, L_f = _field_harmonics(pack, field, tol=tol, l_cap=l_cap, device=device)   # (n_w, (L_f+1)^2) complex
    if n_gates:
        tail_all = np.zeros(n_grp)
        for l in range(L + 1, min(L + 4, T_ab.shape[0])):
            tail_all += (2 * l + 1) * T_ab[l]
        return _closed_with_background(pack, 
            per, live, g_off, n_grp, kappa, m_hat, w, n_bg, L, k_max, tail_all, F_sh, L_f,
            None if field is None else P0["b0_dir"], keep, tol, l_cap, n_acq, _ph, run, limit, device)
    L_tot = L + L_f
    want_l, want_n = (None, None) if keep is None else (keep[0], keep[1])
    keep_l = L_tot if want_l is None else min(int(want_l), L_tot)
    keep_n = L_tot if want_n is None else min(int(want_n), L_tot)
    n_feat = so3.n_so3_coeffs(keep_l, keep_n)
    _ph("harmonics", L=int(L), L_f=int(L_f), keep_l=int(keep_l), keep_n=int(keep_n), n_feat=int(n_feat))
    if field is None and kind == "torch":
        # every order's bodies from the device's (nc, R, 1) products against a unit factor; n within keep_n
        from .pose_device import field_bodies_torch
        one = torch.ones((n_w, 1), dtype=torch.float32, device=t_dev); nil = torch.zeros_like(one)
        bodies = [np.empty((n_grp, 2 * (so3._n_cols(l, keep_n) // 2) + 1)) for l in range(keep_l + 1)]
        off_l = np.cumsum([0] + [2 * l + 1 for l in range(keep_l + 1)])
        for lo in range(0, n_grp, TORCH_GROUPS):
            sl = slice(lo, min(lo + TORCH_GROUPS, n_grp))
            if run is not None:
                run.progress(lo, n_grp, unit="groups")
            B = field_bodies_torch(kappa[:, sl], m_hat[:, sl, :], w, one, nil, keep_l, range(keep_l + 1),
                                   n_bessel=so3.miller_start_order(keep_l, k_max), device=t_dev).real[:, :, 0].cpu().numpy()
            for l in range(keep_l + 1):
                k = so3._n_cols(l, keep_n) // 2
                bodies[l][sl] = B[:, off_l[l] + l - k:off_l[l] + l + k + 1]
    elif field is None:
        cos_z = m_hat[:, :, 2]
        J_all = _jn_all(L, kappa)                                          # (L+1, n_w, n_grp): the bodies read them here
        J = [J_all[l] for l in range(L + 1)]
        # ---- gradient only: one body per order and group, outer product with the direction harmonics
        bodies = [None] * (keep_l + 1)                                      # per order: (n_grp, 2k+1)
        if keep_n == 0:                                                     # n = 0 only: the Legendre of the angle to the axis
            for l in range(keep_l + 1):
                bodies[l] = np.sqrt((2 * l + 1) / (4 * np.pi)) * so3.rayleigh_body(J[l], so3.legendre(l, cos_z), w[:, None]).sum(0)[:, None]
        else:
            # the body side: every walker's vector direction's harmonics, all orders in one recurrence pass,
            # in chunks of groups sized to ~256 MB
            for l in range(keep_l + 1):
                bodies[l] = np.empty((n_grp, 2 * (so3._n_cols(l, keep_n) // 2) + 1))
            n_cols = (keep_l + 1) ** 2
            step = max(1, int(2.5e8 / (8 * n_w * n_cols)))
            for lo in range(0, n_grp, step):
                sl = slice(lo, min(lo + step, n_grp))
                nc = sl.stop - sl.start
                if run is not None:
                    run.progress(lo, n_grp, unit="groups")
                X = host_bodies(kappa[:, sl], m_hat[:, sl, :], w, keep_l, range(keep_l + 1), keep_n, J=J_all[:, :, sl])
                for l in range(keep_l + 1):
                    bodies[l][sl] = X[l].sum(0)                                          # (nc, 2k+1)
    else:
        # ---- gradient x field: the outer product of the two body expansions per walker, summed over the
        # walkers per group, then coupled on both indices into the total order L_tot
        b_lab = np.asarray(P0["b0_dir"], np.float64); b_lab = b_lab / np.linalg.norm(b_lab)
        Yb = harmonics.real_sh(L_f, b_lab[None, :], full=True)[0]                 # ((L_f+1)^2,): the field direction, lab side
        # the field factor as two contiguous real blocks, for field_bodies' host route (BLAS does not take a
        # .real view's 16-byte stride) and for the float32 copies its device route makes
        F_re, F_im = np.ascontiguousarray(F_sh.real), np.ascontiguousarray(F_sh.imag)
        n_cols = (L + 1) ** 2
        l_used = [l for l in range(L + 1) if l <= keep_l + L_f]
        l_off = {}; n_rows = 0
        for l in l_used:
            l_off[l] = n_rows; n_rows += 2 * l + 1
        # the bodies of every gradient order against every field order in ONE product over the walkers per chunk
        # of groups: B[g, (l, n), (l', m')] = sum_w w j_l(kappa) Y_ln(m^) a_l'm'(w)
        B_full = np.empty((n_grp, n_rows, F_sh.shape[1]), np.complex128)
        from .pose_device import field_bodies, field_bodies_torch
        n_bessel = so3.miller_start_order(max(l_used), k_max)                   # the Miller recurrence's start order
        step = max(1, int(2.5e8 / (8 * n_w * n_cols)))                       # groups per ~256 MB of host harmonics (the numpy route)
        if kind == "torch":                                                 # the device's own layout is B_full's
            F_re, F_im = (torch.as_tensor(F_re, dtype=torch.float32, device=t_dev),
                          torch.as_tensor(F_im, dtype=torch.float32, device=t_dev))
            for lo in range(0, n_grp, TORCH_GROUPS):
                sl = slice(lo, min(lo + TORCH_GROUPS, n_grp))
                if run is not None:
                    run.progress(lo, n_grp, unit="groups")
                B_full[sl] = field_bodies_torch(kappa[:, sl], m_hat[:, sl, :], w, F_re, F_im, L, l_used,
                                                n_bessel=n_bessel, device=t_dev).cpu().numpy()
        for lo in range(0, n_grp if kind != "torch" else 0, step):
            sl = slice(lo, min(lo + step, n_grp)); nc = sl.stop - sl.start
            if run is not None:
                run.progress(lo, n_grp, unit="groups")
            # the Bessel values, the harmonics and the stacked bodies of this chunk of groups against the field
            # factor, formed where the walkers are; only the (rows, (L_f+1)^2) result returns
            B_c = field_bodies(kappa[:, sl], m_hat[:, sl, :], w, F_re, F_im, L, l_used, n_bessel=n_bessel)
            row = 0
            for l in l_used:
                B_full[sl, l_off[l]:l_off[l] + 2 * l + 1] = B_c[row:row + nc * (2 * l + 1)].reshape(nc, 2 * l + 1, -1)
                row += nc * (2 * l + 1)
        _ph("couplings", L=int(L), L_f=int(L_f))
        offs = {}
        off = 0
        for Lc in range(keep_l + 1):
            offs[Lc] = off; off += (2 * Lc + 1) * (2 * (so3._n_cols(Lc, keep_n) // 2) + 1)
        # the body side of every coupling once for all groups; the lab side per acquisition below
        # the coupling tables of every (l, l') pair, their coupled orders side by side: one product per pair on the
        # body index (all groups) and one per pair and acquisition on the lab index, instead of one per order
        tables = {}                                                         # (l, lp) -> (Ls, K_lab, K_body, lab slices, body slices)
        for l in l_used:
            for lp in range(L_f + 1):
                Ls = [Lc for Lc in range(abs(l - lp), min(l + lp, keep_l) + 1)]
                if not Ls:
                    continue
                K = so3.coupling(l, lp)
                K_lab = np.concatenate([K[Lc] for Lc in Ls], axis=1)                     # ((2l+1)(2l'+1), sum 2Lc+1)
                K_body = np.concatenate([K[Lc].conj()[:, Lc - so3._n_cols(Lc, keep_n) // 2:Lc + so3._n_cols(Lc, keep_n) // 2 + 1]
                                         for Lc in Ls], axis=1)                            # ((2l+1)(2l'+1), sum 2kk+1)
                lab_sl, body_sl, o1, o2 = {}, {}, 0, 0
                for Lc in Ls:
                    kk = so3._n_cols(Lc, keep_n) // 2
                    lab_sl[Lc] = slice(o1, o1 + 2 * Lc + 1); o1 += 2 * Lc + 1
                    body_sl[Lc] = slice(o2, o2 + 2 * kk + 1); o2 += 2 * kk + 1
                tables[(l, lp)] = (Ls, K_lab, K_body, lab_sl, body_sl)
        bodies_c = {}                                                       # (l, lp) -> (n_grp, sum 2kk+1)
        for l in l_used:
            B_all = B_full[:, l_off[l]:l_off[l] + 2 * l + 1, :]              # (n_grp, 2l+1, (L_f+1)^2)
            for lp in range(L_f + 1):
                if (l, lp) not in tables:
                    continue
                blp = harmonics.sh_block(lp, True)
                B = B_all[:, :, blp].reshape(n_grp, -1)                                 # (n_grp, (2l+1)(2l'+1))
                bodies_c[(l, lp)] = B @ tables[(l, lp)][2]
    # what the expansion cannot hold pointwise: the orders above the band it was built to, as a bound from
    # |P_l| <= 1 -- below tol by construction
    tail_all = np.zeros(n_grp)
    for l in range(L + 1, min(L + 4, T_ab.shape[0])):
        tail_all += (2 * l + 1) * T_ab[l]
    # ---- the lab side and the assembly, per acquisition
    out = [None] * n_acq
    for c in live:
        q = per[c]; n_meas = q["n_meas"]; group = q["group"] + g_off[c]     # the measurements' groups on the axis
        g_sl = slice(g_off[c], g_off[c] + len(q["first"]))
        Yg = harmonics.real_sh(L, q["g_hat"], full=True)                             # (n_meas, (L+1)^2): the lab side
        coeffs = np.zeros((n_meas, n_feat), np.complex128)
        if field is None:
            off = 0
            for l in range(keep_l + 1):
                k = so3._n_cols(l, keep_n) // 2
                blk = harmonics.sh_block(l, True)
                body_i = bodies[l][group]                                                      # (n_meas, 2k+1)
                block = _r_so3.rayleigh_block_gain(l, l) * Yg[:, blk][:, :, None] * body_i[:, None, :]
                coeffs[:, off:off + (2 * l + 1) * (2 * k + 1)] = block.reshape(n_meas, -1)
                off += (2 * l + 1) * (2 * k + 1)
        else:
            for l in l_used:
                bl = harmonics.sh_block(l, True)
                for lp in range(L_f + 1):
                    if (l, lp) not in tables:
                        continue
                    Ls, K_lab, _K_body, lab_sl, body_sl = tables[(l, lp)]
                    blp = harmonics.sh_block(lp, True)
                    # lab: Lam[i, (m, n')] = Y_lm(g^_i) Y_l'n'(b^), against every coupled order at once
                    Lam = (Yg[:, bl][:, :, None] * Yb[blp][None, None, :]).reshape(n_meas, -1)
                    lab_all = Lam @ K_lab                                       # (n_meas, sum 2Lc+1)
                    body_all = bodies_c[(l, lp)][group]                         # (n_meas, sum 2kk+1)
                    for Lc in Ls:
                        kk = so3._n_cols(Lc, keep_n) // 2
                        lab = lab_all[:, lab_sl[Lc]]                           # (n_meas, 2Lc+1)
                        body = body_all[:, body_sl[Lc]]                        # (n_meas, 2kk+1)
                        block = _r_so3.rayleigh_block_gain(l, Lc) * lab[:, :, None] * body[:, None, :]
                        o = offs[Lc]
                        coeffs[:, o:o + (2 * Lc + 1) * (2 * kk + 1)] += block.reshape(n_meas, -1)
        resp = PoseResponse(coeffs, keep_l, keep_n, misfit=tail_all[group] + q["bound"], floor=1.0 / np.sqrt(n_w),
                            phase_amplitude=float(kappa[:, g_sl].max()) if n_w * n_grp else 0.0, n_samples=0)
        resp.n_bodies = len(q["first"])                                        # the distinct waveforms contracted
        resp.field_lmax = L_f
        resp.route = "closed"
        out[c] = resp
    return out


def _closed_with_background(pack, per, live, g_off, n_grp, kappa, m_hat, w, n_bg, L, k_max, tail_all, F_sh, L_f,
                            b0_dir, keep, tol, l_cap, n_acq, _ph, run, limit, device="numpy"):
    """The closed form of :func:`_pose_coeffs_closed_many` for acquisitions played in a magnet with its own
    gradient (dmrai-lab/dmipy-sim#565): the background as a second plane-wave factor.

    **The phase.** A magnet that is not uniform adds a constant ``g0`` to the physical gradient through every
    pulse and dead time (:func:`_background_of`), and it accrues through the effective gate ``e(t)``
    (:attr:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence.effective_gate`) like everything else. So
    measurement ``i`` plays two directions with two time courses, ``G_i(t) = q_i s_i(t) + g0_i e(t)``, and
    walker ``w``'s phase at pose ``R`` is

        phi_iw(R) = q_i . R m_iw + g0_i . R n_w,      n_w = gamma int e(t) r_w(t) dt,

    ``m`` the encoding's vector and ``n_w`` the walker's BACKGROUND vector (the column the time-segment layout
    stores per sequence group), both contracted through the windows from the stored bands.

    **The second factor.** ``exp(i g0 . R n) = sum_l 4 pi i^l j_l(|g0| |n|) sum_k Y_lk(n^) Y_lk(R^T g0^)`` is
    a function of the rotated background direction exactly as the field factor is of the rotated field
    direction: its body side is ``4 pi i^l j_l(|g0| |n_w|) Y_l(n^_w)`` per walker, its lab side ``Y_l(g0^_i)``.
    It is coupled to the gradient's Rayleigh expansion with the real Clebsch-Gordan tables (:func:`so3.coupling`)
    on the body index and on the lab index, as the field factor is. With the field on too, the field and
    background factors are first coupled walker by walker into one factor of order ``Lambda`` (body side
    ``sum a_l'k' c_l''k'' conj K``, lab side ``sum Y_l'(b^) Y_l''(g0^) K``), which is then coupled with the
    gradient: the product of three Wigner blocks, two couplings.

    **What makes it exact.** The encoding left once ``g0 e(t)`` is taken out is one direction per measurement
    (or one within #561's residual bound, which is then added to the misfit); ``g0`` is constant over the
    acquisition; and it accrues through the acquisition's own effective gate. A body depends on ``|g0|``
    (through ``j_l``) and on the gate (through ``n_w``), never on ``g0``'s direction, so the bodies are per
    (waveform, ``|g0|``) group and the factor per (``|g0|``, gate) -- one per encoding class of a machine --
    while each measurement's ``g0^`` enters on the lab side alone.

    **The band and the bound.** The background's band ``L_b`` is the first order whose weighted Bessel tail
    ``(2l+1) sum_w |w_w| |j_l(|g0| |n_w|)|`` is below ``tol`` for every factor. ``|g0| |n_w|`` is a few
    tenths of a radian at the Swoop's 1.4 mT/m, so ``L_b`` is a handful of orders. Walker by walker
    ``|e^{ia} e^{ib} - T_a T_b| <= r_b + r_a (1 + r_b)`` for truncations ``T`` with remainders ``r``, so the
    misfit is the gradient's tail plus the background's times ``1 +`` the gradient's largest per-walker
    remainder, plus the residual bound. An acquisition whose encoding is not one direction to that bound has
    already been sent to the quadrature.

    ``device`` as in :func:`_pose_coeffs_closed_many`: on torch the factor, the bodies and their coupling on the
    body index stay on its device, and the lab side reads the coupled bodies (``(groups, a few)`` per order and
    channel) in one transfer per background factor."""
    from . import so3
    from .pose_device import bessel_tails, route
    kind, t_dev = route(device)
    if kind == "torch":
        import torch
        put = lambda a: torch.as_tensor(a, device=t_dev)
        new = lambda shape: torch.empty(shape, dtype=torch.complex128, device=t_dev)
    else:
        put = lambda a: a
        new = lambda shape: np.empty(shape, np.complex128)
    n_w = w.shape[0]
    # one background factor per (|g0|, gate): a bucket
    beta_g = np.zeros(n_grp); gate_g = np.zeros(n_grp, np.int64)
    for c in live:
        q = per[c]; sl = slice(g_off[c], g_off[c] + len(q["first"]))
        beta_g[sl] = q["beta"][q["first"]]; gate_g[sl] = q["gate_id"]
    keys, bucket = np.unique(np.stack([beta_g, gate_g.astype(np.float64)], axis=1), axis=0, return_inverse=True)
    bucket = np.asarray(bucket).reshape(-1)
    k_gate = keys[:, 1].astype(np.int64)
    r_n = np.linalg.norm(n_bg, axis=2)                                    # (n_w, n_gates)
    n_hat = n_bg / np.where(r_n > 0, r_n, 1.0)[:, :, None]
    n_hat[r_n == 0] = (0.0, 0.0, 1.0)
    x = keys[:, 0][None, :] * r_n[:, k_gate]                              # (n_w, n_buckets): |g0| |n_w|, radians
    x_max = float(x.max()) if x.size else 0.0
    _ph("background", n_buckets=int(len(keys)), phase_amplitude=x_max)
    L_b = 0
    T_bg = bessel_tails(x, w, min(l_cap, int(np.ceil(x_max)) + 12), device=device)
    while L_b < l_cap:
        if L_b + 1 >= T_bg.shape[0]:
            T_bg = bessel_tails(x, w, min(l_cap, T_bg.shape[0] + 12), device=device)
        if (2 * (L_b + 1) + 1) * T_bg[L_b + 1].max() < tol:
            break
        L_b += 1
    tail_bg = np.zeros(len(keys))
    for l in range(L_b + 1, min(L_b + 4, T_bg.shape[0])):
        tail_bg += (2 * l + 1) * T_bg[l]
    J_top = so3.spherical_jn_all(L + 3, np.array([k_max]))[:, 0]         # the gradient's largest per-walker remainder
    r_a = float(sum((2 * l + 1) * abs(J_top[l]) for l in range(L + 1, L + 4)))
    # the factor's channels: (order Lambda, its body columns, how its lab side is formed)
    Yb = None
    channels, n_cols, K_fb = _factor_channels(None if F_sh is None else L_f, L_b)
    if F_sh is not None:
        b_lab = np.asarray(b0_dir, np.float64); b_lab = b_lab / np.linalg.norm(b_lab)
        Yb = harmonics.real_sh(L_f, b_lab[None, :], full=True)[0]
    Lam_max = L_f + L_b
    Y_n = [put(harmonics.real_sh(L_b, n_hat[:, j, :], full=True)) for j in range(n_hat.shape[1])]
    F_sh_k = None if F_sh is None else put(F_sh)
    K_fb_k = {} if F_sh is None else {pair: {Lam: put(K.conj()) for Lam, K in Kp.items()} for pair, Kp in K_fb.items()}

    def factor(k):
        """The per-walker factor of bucket ``k``, ``(n_w, n_cols)`` complex, where the route keeps its walkers."""
        return _factor_of(put(so3.spherical_jn_all(L_b, x[:, k])), Y_n[k_gate[k]], F_sh_k, K_fb_k, channels, L_b,
                          n_cols, new)

    L_tot = L + Lam_max
    want_l, want_n = (None, None) if keep is None else (keep[0], keep[1])
    keep_l = L_tot if want_l is None else min(int(want_l), L_tot)
    keep_n = L_tot if want_n is None else min(int(want_n), L_tot)
    n_feat = so3.n_so3_coeffs(keep_l, keep_n)
    _ph("harmonics", L=int(L), L_f=int(L_f), L_b=int(L_b), keep_l=int(keep_l), keep_n=int(keep_n), n_feat=int(n_feat))
    l_used = [l for l in range(L + 1) if l <= keep_l + Lam_max]
    offs, tables = _coupling_tables(l_used, Lam_max, keep_l, keep_n)   # (l, Lambda) -> (Ls, K_lab3, K_body, slices)
    n_bessel = so3.miller_start_order(max(l_used), k_max)                     # the Miller recurrence's start order
    step = max(1, int(2.5e8 / (8 * n_w * (L + 1) ** 2)))                   # groups per ~256 MB of host harmonics
    # on the host, only the products the retained azimuthal band couples (pose_device.paired_bodies); the device
    # forms every product in one fused pass
    col_n = np.zeros(n_cols, np.int64)
    for Lam, cols, _kind in channels:
        col_n[cols] = np.abs(np.arange(-Lam, Lam + 1))
    host = kind == "numpy"
    paired = host and keep_n < Lam_max
    K_body_k = {}                                                         # the body-side tables on the torch device
    l_off = dict(zip(l_used, np.cumsum([0] + [2 * l + 1 for l in l_used[:-1]])))   # each order's rows in a body
    perm = np.argsort(col_n, kind="stable") if paired else np.arange(n_cols)   # the factor's columns by |N|
    at = np.empty_like(perm); at[perm] = np.arange(n_cols)                      # a column's place after the sort
    if paired:
        step = max(1, int(5e8 / (8 * n_w * sum(2 * l + 1 for l in l_used))))    # groups per ~0.5 GB of bodies
    out = [None] * n_acq
    done = 0
    shell_dev = np.zeros(n_grp)                                           # a shell row's departure from its shape
    for c in live:
        q = per[c]; n_meas = q["n_meas"]; group = q["group"] + g_off[c]
        g_sl = slice(g_off[c], g_off[c] + len(q["first"]))
        Yg = harmonics.real_sh(L, q["g_hat"], full=True)                        # (n_meas, (L+1)^2): the gradient's lab side
        g0 = q["g0"]
        beta = np.linalg.norm(g0, axis=1)
        u_dirs, inv = np.unique(np.where(beta[:, None] > 0, g0 / np.where(beta > 0, beta, 1.0)[:, None], (0.0, 0.0, 1.0)),
                                axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        lam = _factor_lab(channels, harmonics.real_sh(L_b, u_dirs, full=True), Yb, K_fb)   # per channel: (n_u, 2 Lambda + 1)
        coeffs = np.zeros((n_meas, n_feat), np.complex128)
        M_lab = {}                                                        # (l, channel) -> (n_u, 2l+1, sum 2Lc+1)
        for k in np.unique(bucket[g_sl]):
            if kind == "torch":
                F = factor(int(k))                                       # the torch route forms every pair: no sort
                F_re, F_im = F.real.contiguous(), F.imag.contiguous()
            else:
                F = factor(int(k))[:, perm]
                F_re, F_im = np.ascontiguousarray(F.real), np.ascontiguousarray(F.imag)
            del F
            grp = np.flatnonzero(bucket[g_sl] == k) + g_off[c]              # this acquisition's groups of the bucket
            def assemble(idx, B3, coupled):
                """Add the bodies of the groups ``idx`` to their measurements' coefficients: from ``B3`` (the
                host's bodies, coupled here on the body index) or from ``coupled`` (the torch route's, coupled
                on its device), on the lab side per order and channel."""
                nc = len(idx)
                where = np.full(n_grp, -1, np.int64); where[idx] = np.arange(nc)
                sel = np.flatnonzero(where[group] >= 0)                    # the measurements whose bodies these are
                pos = where[group[sel]]
                for l in l_used:
                    bl = harmonics.sh_block(l, True)
                    B_l = None if coupled is not None else B3[:, l_off[l]:l_off[l] + 2 * l + 1, :]
                    Yg_l = Yg[sel][:, bl]                                              # (n_sel, 2l+1)
                    for ci, (Lam, cols, _ch) in enumerate(channels):
                        if (l, Lam) not in tables:
                            continue
                        Ls, K_lab3, K_body, lab_sl, body_sl = tables[(l, Lam)]
                        body_all = (coupled[(l, ci)] if coupled is not None
                                    else B_l[:, :, at[cols]].reshape(nc, -1) @ K_body)  # (nc, sum 2kk+1)
                        if (l, ci) not in M_lab:                                       # the lab side's coupling, per direction of g0
                            M_lab[(l, ci)] = np.einsum("uM,iMs->uis", lam[ci], K_lab3)
                        M_lam = M_lab[(l, ci)]
                        lab_all = (Yg_l @ M_lam[0]) if len(u_dirs) == 1 else np.einsum("ni,nis->ns", Yg_l, M_lam[inv[sel]])
                        body_all = body_all[pos]
                        for Lc in Ls:
                            kk = so3._n_cols(Lc, keep_n) // 2
                            block = _r_so3.rayleigh_block_gain(l, Lc) * lab_all[:, lab_sl[Lc]][:, :, None]\
                                * body_all[:, body_sl[Lc]][:, None, :]
                            o = offs[Lc]
                            coeffs[sel, o:o + (2 * Lc + 1) * (2 * kk + 1)] += block.reshape(len(sel), -1)

            got_idx, got = [], []                                         # the torch route's bodies, kept on its device
            for idx, B3, dev in _background_bodies(pack, grp, q["s_first"][grp - g_off[c]], kappa, m_hat, w, F_re, F_im,
                                                   L, l_used, l_off, col_n[perm], keep_n, paired, host or kind == "torch",
                                                   step, n_bessel, limit, device=device):
                nc = len(idx)
                shell_dev[idx] = dev
                if run is not None:
                    run.progress(done, n_grp, unit="groups")
                done += nc
                if kind != "torch":
                    assemble(idx, B3, None)
                    continue
                got_idx.append(idx); got.append(B3)
            if got:
                # the bucket's bodies side by side on the device, every (order, channel)'s body side coupled there
                # and read back in one transfer; the lab side then runs once for the bucket's groups
                idx = np.concatenate(got_idx); B3 = torch.cat(got) if len(got) > 1 else got[0]
                del got
                nc = len(idx)
                keys_ = [(l, ci) for l in l_used for ci, (Lam, _c, _k) in enumerate(channels) if (l, Lam) in tables]
                outs = []
                for l in l_used:
                    B_l = B3[:, l_off[l]:l_off[l] + 2 * l + 1]
                    for ci, (Lam, cols, _k) in enumerate(channels):
                        if (l, Lam) not in tables:
                            continue
                        if (l, Lam) not in K_body_k:
                            K_body_k[(l, Lam)] = put(tables[(l, Lam)][2])
                        outs.append((B_l[:, :, cols].reshape(nc, -1) @ K_body_k[(l, Lam)]).reshape(-1))
                flat = torch.cat(outs).cpu().numpy() if outs else np.zeros(0, np.complex128)
                coupled, o = {}, 0
                for key_, t_ in zip(keys_, outs):
                    coupled[key_] = flat[o:o + t_.numel()].reshape(nc, -1); o += t_.numel()
                del outs, B3
                assemble(idx, None, coupled)
        misfit = tail_all[group] + q["bound"] + tail_bg[bucket[group]] * (1.0 + r_a) + shell_dev[group]
        resp = PoseResponse(coeffs, keep_l, keep_n, misfit=misfit, floor=1.0 / np.sqrt(n_w),
                            phase_amplitude=float(kappa[:, g_sl].max()) if n_w * n_grp else 0.0, n_samples=0)
        resp.n_bodies = len(q["first"])
        resp.field_lmax = L_f
        resp.background_lmax = L_b
        resp.route = "closed"
        out[c] = resp
    return out


def _background_bodies(pack, grp, s_first, kappa, m_hat, w, F_re, F_im, L, l_used, l_off, col_n, keep_n, paired, host,
                       step, n_bessel, limit, device="numpy"):
    """The bodies of the groups ``grp`` (one acquisition's, one background factor) against the factor ``F``, in
    chunks: yields ``(idx, B, dev)`` with ``B[g, (l, n), j] = sum_w w_w j_l(kappa_wg) Y_ln(m^_wg) F_wj``
    ``(nc, R, n_f)``, the orders ``l_used`` at the offsets ``l_off``, and ``dev`` ``(nc,)`` what that costs the
    misfit (below).

    **A shell is one body in powers of its amplitude.** A machine's class plays every row at its own delivered
    amplitude, so a shell's rows are as many groups; but they play one SHAPE, ``s_g(t) = a_g u(t)``, so their
    vectors are ``a_g mu_w`` with one ``mu_w`` per walker, and ``j_l(a r) = sum_k c_lk (a r)^{l+2k}`` with
    ``c_lk = (-1)^k / (2^k k! (2l+2k+1)!!)`` makes every row's body a polynomial in its amplitude:

        B_g = sum_k (a_g / A)^{l+2k} M_k,     M_k = c_lk sum_w w_w (A |mu_w|)^{l+2k} Y_ln(mu^_w) F_w,

    ``A`` the shell's largest amplitude. The walkers are contracted once per power instead of once per row. A
    row's waveform is its shape times its amplitude only nearly -- a machine's Maxwell term along the encoding
    goes as the square of the amplitude, and its float32 rounding -- so its own vector ``m_gw`` differs from
    ``(a_g / A) m_refw`` by ``dm_gw``; its phase at any pose by at most ``|dm_gw|``, and ``dev_g = sum_w |w_w|
    |dm_gw|`` is added to its misfit. Rows are one shape when their waveforms over their amplitudes agree to
    ``SHELL_RTOL``, and a shell takes the series only when every row's ``dev_g`` is within ``limit`` (the closed
    form's ``direction_tol``: a tenth of the floor by default), as a nearly single-direction waveform does. The
    series is cut where its next term is below ``SHELL_SERIES_TOL`` at the shell's largest phase, and is taken on
    the host (and on torch, in float64 on its device: :func:`_background_bodies_torch`) when that phase is at most ``SHELL_SERIES_MAX_PHASE`` (its terms then cancel to within a few digits
    of float64) and the shell has more rows than powers; otherwise each group is contracted on its own."""
    from . import so3
    from .pose_device import field_bodies, paired_bodies, paired_products, route
    kind, t_dev = route(device)
    if kind == "torch":
        import torch
        w_abs = torch.as_tensor(np.abs(w), device=t_dev)
    n_w = w.shape[0]
    R = sum(2 * l + 1 for l in l_used)
    amp = np.abs(s_first).max(axis=1) if s_first.size else np.zeros(0)
    shells = []                                                             # (group positions, use the series)
    live = np.flatnonzero(amp > 0)
    if host and live.size:
        shape = s_first[live] / amp[live][:, None]
        sh_group, sh_first = _group_waveforms(shape, rtol=SHELL_RTOL)
        for h in range(len(sh_first)):
            shells.append(live[sh_group == h])
    rest = np.setdiff1d(np.arange(len(grp)), np.concatenate(shells) if shells else np.zeros(0, np.int64))
    series, single = [], [rest]
    for members in shells:
        g_ref = members[np.argmax(amp[members])]
        x = kappa[:, grp[g_ref]]
        x_max = float(x.max())
        K = 0
        c = {l: [1.0 / float(np.prod(np.arange(2 * l + 1, 0, -2, dtype=np.float64)))] for l in l_used}
        while max(abs(c[l][K]) * x_max ** (l + 2 * K) for l in l_used) > SHELL_SERIES_TOL:
            for l in l_used:
                c[l].append(-c[l][K] / (2.0 * (K + 1) * (2 * l + 2 * K + 3)))
            K += 1
        dev = np.zeros(len(members))
        if x_max <= SHELL_SERIES_MAX_PHASE and len(members) > K + 1:
            t = amp[members] / amp[g_ref]
            for lo in range(0, len(members), 64):                         # each row's departure from the shell's shape
                gg = grp[members[lo:lo + 64]]
                if kind == "torch":
                    tt = torch.as_tensor(t[lo:lo + 64], device=t_dev)
                    dm = kappa[:, gg, None] * m_hat[:, gg, :] - (tt[None, :, None] * x[:, None, None]) * m_hat[:, grp[g_ref], None, :]
                    dev[lo:lo + 64] = (w_abs @ torch.linalg.vector_norm(dm, dim=2)).cpu().numpy()
                    continue
                dm = kappa[:, gg, None] * m_hat[:, gg, :] - (t[lo:lo + 64][None, :, None] * x[:, None, None])\
                    * m_hat[:, grp[g_ref], None, :]
                dev[lo:lo + 64] = np.abs(w) @ np.linalg.norm(dm, axis=2)
        if x_max <= SHELL_SERIES_MAX_PHASE and len(members) > K + 1 and float(dev.max()) <= limit:
            series.append((members, g_ref, x, K, c, dev))
        else:
            single.append(members)
    row_n = np.concatenate([np.abs(np.arange(-l, l + 1)) for l in l_used])
    if kind == "torch":
        yield from _background_bodies_torch(pack, grp, series, single, amp, kappa, m_hat, w, F_re, F_im, L, l_used, l_off,
                                                 n_bessel, step, t_dev)
        return
    for members, g_ref, x, K, c, dev in series:
        Y = harmonics.real_sh(L, m_hat[:, grp[g_ref], :], full=True)             # (n_w, (L+1)^2): the shell's vector directions
        M = np.empty((K + 1, R, F_re.shape[1]), np.complex128)
        for k in range(K + 1):
            X = np.empty((n_w, R))
            for l in l_used:
                X[:, l_off[l]:l_off[l] + 2 * l + 1] = so3.rayleigh_body((x ** (l + 2 * k))[:, None], Y[:, harmonics.sh_block(l, True)], (w * c[l][k])[:, None])
            M[k] = paired_products(X, row_n, F_re, F_im, col_n, keep_n) if paired else (X.T @ F_re) + 1j * (X.T @ F_im)
        t = amp[members] / amp[g_ref]                                      # (n_m,): each row's amplitude in the shell's
        l_row = np.concatenate([np.full(2 * l + 1, l) for l in l_used])
        chunk = max(1, int(2.5e8 / (16 * R * F_re.shape[1])))
        for lo in range(0, len(members), chunk):
            mm = members[lo:lo + chunk]
            powers = t[lo:lo + chunk][:, None, None] ** (l_row[None, None, :] + 2 * np.arange(K + 1)[None, :, None])
            yield grp[mm], np.einsum("gkr,krj->grj", powers, M), dev[lo:lo + chunk]
    for members in single:
        for lo in range(0, len(members), step):
            idx = grp[members[lo:lo + step]]; nc = len(idx)
            if not nc:
                continue
            if paired:
                B_c = paired_bodies(kappa[:, idx], m_hat[:, idx, :], w, F_re, F_im, L, l_used, col_n, keep_n)
            else:
                B_c = field_bodies(kappa[:, idx], m_hat[:, idx, :], w, F_re, F_im, L, l_used, n_bessel=n_bessel)
            B3 = np.empty((nc, R, F_re.shape[1]), np.complex128)
            row = 0
            for l in l_used:
                B3[:, l_off[l]:l_off[l] + 2 * l + 1] = B_c[row:row + nc * (2 * l + 1)].reshape(nc, 2 * l + 1, -1)
                row += nc * (2 * l + 1)
            yield idx, B3, np.zeros(nc)


def _background_bodies_torch(pack, grp, series, single, amp, kappa, m_hat, w, F_re, F_im, L, l_used, l_off, n_bessel,
                             step, t_dev):
    """:func:`_background_bodies`' contractions on the torch device ``t_dev``, for the shells and the single groups
    the host's choice made: a shell's powers ``M_k`` in float64 (its terms cancel, as on the host), a single
    group's bodies through :func:`pose_device.field_bodies_torch` in float32. Yields ``(idx, B, dev)`` with ``B``
    on the device, ``(nc, R, n_f)`` complex128 in the host's layout, and ``dev`` on the host."""
    import torch
    from . import so3
    from .pose_device import field_bodies_torch, real_sh_torch
    n_w = w.shape[0]
    R = sum(2 * l + 1 for l in l_used)
    w_d = torch.as_tensor(w, device=t_dev)
    n_f = F_re.shape[1]
    l_row = np.concatenate([np.full(2 * l + 1, l) for l in l_used])
    sh_cols = torch.as_tensor(np.concatenate([np.arange(l * l, l * l + 2 * l + 1) for l in l_used]), device=t_dev)
    l_row_d = torch.as_tensor(l_row, device=t_dev, dtype=torch.float64)
    for members, g_ref, x, K, c, dev in series:
        Y = real_sh_torch(L, m_hat[:, grp[g_ref], :])[:, sh_cols]            # (n_w, R) float64
        c_k = torch.as_tensor(np.array([np.concatenate([np.full(2 * l + 1, c[l][k]) for l in l_used]) for k in range(K + 1)]),
                              device=t_dev)                                 # (K+1, R): c_lk per row
        M = torch.empty((K + 1, R, n_f), dtype=torch.complex128, device=t_dev)
        for k in range(K + 1):
            X = so3.rayleigh_body(x[:, None] ** (l_row_d[None, :] + 2 * k), Y, w_d[:, None] * c_k[k][None, :])   # (n_w, R)
            M[k] = torch.complex(X.T @ F_re, X.T @ F_im)
        t = torch.as_tensor(amp[members] / amp[g_ref], device=t_dev)
        chunk = TORCH_GROUPS
        for lo in range(0, len(members), chunk):
            mm = members[lo:lo + chunk]
            powers = t[lo:lo + chunk][:, None, None] ** (l_row_d[None, None, :] + 2 * torch.arange(K + 1, device=t_dev,
                                                                                                     dtype=torch.float64)[None, :, None])
            yield grp[mm], torch.einsum("gkr,krj->grj", powers.to(torch.complex128), M), dev[lo:lo + chunk]
    F32 = (F_re.to(torch.float32), F_im.to(torch.float32))
    for members in single:
        for lo in range(0, len(members), TORCH_GROUPS):
            idx = grp[members[lo:lo + TORCH_GROUPS]]
            if len(idx):
                yield idx, field_bodies_torch(kappa[:, idx], m_hat[:, idx, :], w, *F32, L, l_used, n_bessel=n_bessel,
                                              device=t_dev), np.zeros(len(idx))


def _residual_bounds(pack, per, P0, dt, n_w, ew, norm, device="numpy"):
    """Into each acquisition's ``bound``: for every measurement whose waveform departs from what the expansion plays
    for it -- its group's waveform along its own principal direction, and its group's ``|g0|`` along its own
    background direction (#617) -- a bound on how far that residual can move the ensemble's signal at ANY pose: its
    component off the principal direction, its difference from its group's waveform within the grouping's
    tolerance, a ``b = 0`` row's rounding about zero, its ``|g0|``'s difference from its group's. The residuals
    of an acquisition's measurements are written on their common time courses (an SVD over the measurements and
    axes, to its numerical rank: a machine's Maxwell residual is one ramp-shaped course per shell),
    ``res_i(t) = sum_k u_k(t) c_ik``; a walker's phase at pose ``R`` is then ``sum_k (R^T c_ik) . mu_kw`` with
    ``mu_kw = sum_t u_k(t) r_w(t)`` contracted through the windows as the vectors are, and is bounded over the
    rotations by ``sum_k |c_ik| |mu_kw|`` (:func:`_pose_coeffs_closed_many`). Windows add. The bound is the
    ENSEMBLE's, which is what the misfit bounds: ``|sum_w w_w (e^{i(phi_w + d_w)} - e^{i phi_w})| <= sum_w |w_w|
    |d_w|``, the walkers' bounds weighted as the signal weighs them. ``device`` as in
    :func:`_pose_coeffs_closed_many`: on torch the walkers' contractions run on its device (the SVD of the
    residuals, a few thousand by the waveform's samples, on the host)."""
    from dmipy_replay.replay.compression import read_position_coeffs
    from .pose_device import route
    todo = [c for c, q in enumerate(per) if q is not None and q["residual"].size]
    if not todo:
        return
    kind, t_dev = route(device)
    live = np.asarray(ew) != 0
    w_live = np.abs(np.asarray(ew, np.float64)[live]) / float(norm)
    per_walker = {c: 0.0 for c in todo}                                    # (n_live, n_r) per acquisition, windows summed
    for seg, t0, T_s in P0["windows"]:
        C = read_position_coeffs(seg.arrays, dtype=np.float64).reshape(n_w, -1)[live]
        if kind == "torch":
            import torch
            C = torch.as_tensor(np.require(C, requirements="W"), device=t_dev)
        for c in todo:
            q = per[c]; rows = q["residual"]; ref = q["ref"][rows]
            G_s = np.asarray(q["G_wf"], np.float64)                                          # the waveform's own grid
            g = q["g_hat"][rows]
            s_ref = np.where(q["zero"][rows][:, None], 0.0, np.einsum("mtc,mc->mt", G_s[ref], q["g_hat"][ref]))
            res = G_s[rows] - s_ref[:, :, None] * g[:, None, :]                              # (n_r, n_wf, 3)
            if "g0" in q:                                       # the group's |g0| played for the row's own
                d_beta = (q["beta"][rows] - q["beta"][ref]) / np.where(q["beta"][rows] > 0, q["beta"][rows], 1.0)
                res = res + (d_beta[:, None] * q["g0"][rows])[:, None, :] * np.asarray(q["gate"], np.float64)[None, :, None]
            X = res.transpose(0, 2, 1).reshape(-1, res.shape[1])                              # (n_r * 3, n_wf)
            U, S, Vt = np.linalg.svd(X, full_matrices=False)
            k = int(np.sum(S > 1e-12 * S[0])) if S.size and S[0] > 0 else 0
            if k == 0:
                continue
            coef = (U[:, :k] * S[:k]).reshape(len(rows), 3, k)                                # c_ik per axis
            if kind == "torch":
                # every course in one projection, each axis reading its own rows of the coefficients
                Wk = torch.as_tensor(_compile_continuous(Vt[:k, :, None], q["P"]["dt_wf"], seg.K, T_s, t0), device=t_dev)   # (K+2, k)
                mu = torch.stack([C[:, b_::3] @ Wk for b_ in range(3)], dim=2)                 # (n_live, k, 3)
                nrm = torch.linalg.vector_norm(mu, dim=2) @ torch.as_tensor(np.linalg.norm(coef, axis=1).T, device=t_dev)
                per_walker[c] = per_walker[c] + nrm                                       # (n_live, n_r) on the device
                continue
            # every course in ONE projection (as the torch branch above), each axis reading its own rows of the
            # coefficients: one batched projection and 3 BLAS level-3 matmuls over every mode at once (#698)
            Wk = _compile_continuous(Vt[:k, :, None], q["P"]["dt_wf"], seg.K, T_s, t0)          # (K+2, k)
            mu = np.stack([C[:, b_::3] @ Wk for b_ in range(3)], axis=2)                          # (n_live, k, 3)
            per_walker[c] = per_walker[c] + np.linalg.norm(mu, axis=2) @ np.linalg.norm(coef, axis=1).T
    for c in todo:
        if kind == "torch" and not isinstance(per_walker[c], float):
            per[c]["bound"][per[c]["residual"]] += (torch.as_tensor(w_live, device=t_dev) @ per_walker[c]).cpu().numpy()
        elif np.ndim(per_walker[c]):
            per[c]["bound"][per[c]["residual"]] += w_live @ per_walker[c]


def _field_quadratic(pack, P, waveform):
    """The susceptibility phase of every walker as ``a_w + u^T A_w u`` in the field direction ``u`` expressed in
    the CANONICAL frame: ``(a (n_w,), A (n_w, 3, 3))``, the gate-integrated path field basis of the pack (C3 path
    route) scaled by ``B0``, ``chi_iso``, ``chi_aniso``. Raises, as the quadrature route does, when the pack
    cannot supply it."""
    B0, chi_iso, chi_aniso = P["B0"], P["chi_iso"], P["chi_aniso"]
    if _stored_channel(P["ch"], "susc_field_basis") is None:
        raise ValueError("the pose expansion with a field needs the pack's field channel (C3)")
    Psi, names = _path_field_channels(P, waveform)                           # the one read of C3, windows summed
    from dmipy_replay.replay.field import iso_P6
    i_a = names.index("aniso_G_xx") if "aniso_G_xx" in names else None
    a = float(chi_iso) * float(B0) * Psi[:, names.index("iso_local")]
    six = -float(chi_iso) * float(B0) * iso_P6(Psi)
    if chi_aniso and i_a is not None:
        six = six + float(chi_aniso) * float(B0) * Psi[:, i_a:i_a + 6]
    xx, yy, zz, xy, xz, yz = six.T                                         # u^T A u = xx x^2 + ... + 2 xy x y + ...
    A = np.empty((six.shape[0], 3, 3))
    A[:, 0, 0], A[:, 1, 1], A[:, 2, 2] = xx, yy, zz
    A[:, 0, 1] = A[:, 1, 0] = xy; A[:, 0, 2] = A[:, 2, 0] = xz; A[:, 1, 2] = A[:, 2, 1] = yz
    F = pack.substrate_frame                                               # stored -> canonical: A_c = F^T A F
    A = np.einsum("ab,wbc,cd->wad", F.T, A, F)
    return a, A


def _field_harmonics(pack, field, tol=1e-8, l_cap=64, device="numpy"):
    """The harmonics of ``exp(i (a_w + u^T A_w u))`` over the sphere per walker, ``(n_w, (L'+1)^2)``, by a product
    quadrature exact to the band ``L'`` chosen from the phase amplitude: orders are added until the energy in
    the last one is below ``tol`` of the total (``4 pi`` per walker, the phase having unit modulus). A phase
    whose band lies past ``l_cap`` is refused: the expansion is not the route for it, a replay per pose is."""
    import hashlib
    a, A = field
    # the factor depends on the gate and the field, not on the gradient: the encoding classes of a machine pass
    # and the passes of one acquisition share it, keyed by its inputs' bytes (dmrai-lab/dmipy-sim#449)
    key = (hashlib.sha1(np.ascontiguousarray(a, np.float64).tobytes()).hexdigest(),
           hashlib.sha1(np.ascontiguousarray(A, np.float64).tobytes()).hexdigest(), float(tol), int(l_cap), str(device))
    cache = pack.__dict__.setdefault("_field_factor_cache", {})
    if key in cache:
        return cache[key]
    out = _field_harmonics_of(pack, a, A, tol=tol, l_cap=l_cap, device=device)
    if len(cache) >= 2:
        cache.pop(next(iter(cache)))
    cache[key] = out
    return out


def _field_harmonics_of(pack, a, A, tol=1e-8, l_cap=64, device="numpy"):
    """:func:`_field_harmonics` computed: the quadrature and its band, the walkers' factor on the device
    (:func:`pose_device.field_factor`) or in numpy when there is none."""
    from . import so3
    amp = float(np.abs(np.linalg.eigvalsh(A)).max()) if A.size else 0.0
    Lp = int(np.ceil(2.0 * amp)) + 4
    if Lp > l_cap:
        raise ValueError(
            f"the scanner's field sweeps {amp:.1f} radians of phase on this pack, so its pose response reaches "
            f"order ~{Lp}, beyond the cap of {l_cap}. That is a real cost, not a setting: the expansion is "
            f"worth building to share one walk over many poses, and at this sharpness a direct replay per pose "
            f"(orientation=R) is the exact route for it.")
    from .pose_device import field_factor
    while True:
        dirs, wq = so3.sphere_quadrature(Lp + 2, 2 * Lp + 2)
        Y = harmonics.real_sh(Lp, dirs, full=True)                               # (n_q, (Lp+1)^2)
        F = field_factor(a, A, dirs, Y * wq[:, None], device=device)       # (n_w, (Lp+1)^2), on the device it can use
        top = harmonics.sh_block(Lp, True)
        if (np.abs(F[:, top]) ** 2).sum(1).max() <= tol * 4.0 * np.pi or Lp + 4 > l_cap:
            return F, Lp
        Lp += 4


def _pose_coeffs(pack, P, waveform, band=None, keep=None, margin=2, n_check=256, seed=0,
                 chunk=256, over=2, band_cap=12, strict=True):
    """Sample the response over rotations, project it, and check it off the grid.

    The gradient term is exact for any waveform, single- or multi-axis: the phase of walker ``w`` at pose
    ``R`` is ``<R, M_w>`` with ``M_w[a, b] = gamma int G[t, a] r_w[t, b] dt``, so the walk is contracted once
    per measurement and every pose is then a 3x3 inner product. The field term is the same second-rank form
    in the field direction carried into the substrate frame, reached through the six quadratic products of
    the rotated field direction.

    The band follows from those contractions rather than from a setting: ``||M_w||`` is the phase the pose
    modulates, in radians, and the harmonic content of ``exp(i <U, M_w>)`` reaches about that order -- the
    cutoff that makes ``j_l(x)`` negligible for ``l`` beyond ``x``. The quadrature is then oversampled past
    the projection band, because a rule exact only for the band being kept folds everything above it into
    those coefficients, and does so differently at different frames. The misfit is measured at rotations off
    that grid, where such folding cannot hide, and as a worst case rather than a spread.

    The samples themselves -- the phasor sum over the walkers at every rotation of the design, with the field
    term's quadratic form in the rotated field direction -- are :func:`pose_device.pose_samples`, on the device
    in chunks of rotations with the numpy route as its oracle; this method prepares the contractions, projects
    the samples and checks the projection.
    """
    from . import so3
    from dmipy_replay.replay.compression import read_position_coeffs
    G_wf, ew, norm, B0 = P["G_eff_wf"], P["pathway"] * P["ew"], P["norm"], P["B0"]
    b0_dir, chi_iso, chi_aniso = P["b0_dir"], P["chi_iso"], P["chi_aniso"]
    n_meas, n_w = G_wf.shape[0], ew.shape[0]

    # The gradient term at pose R is <R, M_w> with M_w[a, b] = gamma int G_i(t)_a r_w(t)_b dt: the walk is
    # contracted against the waveform once, and every pose after that is a 3x3 inner product. Exact for a
    # multi-axis waveform too, which an expansion in one gradient direction could not take at all.
    Q = np.zeros((n_w, n_meas, 3, 3))
    for seg, t0, T_s in P["windows"]:                                      # the windows' tensors sum (RPK.md 4.3)
        C = read_position_coeffs(seg.arrays, dtype=np.float64).reshape(n_w, -1)
        for a in range(3):
            Wa = _compile_continuous(np.asarray(G_wf, np.float64)[:, :, a][:, :, None], P["dt_wf"], seg.K, T_s, t0)
            for b_ in range(3):
                Q[:, :, a, b_] += C[:, b_::3] @ Wa

    Psi = names = i_a = None
    if B0 is not None:
        if _stored_channel(P["ch"], "susc_field_basis") is None:
            raise ValueError("the pose expansion with a field needs the pack's field channel (C3)")
        from dmipy_replay.replay.field import iso_P6
        Psi, names = _path_field_channels(P, waveform)                     # (n_w, n_ch): the one read of C3, windows summed
        i_a = names.index("aniso_G_xx") if "aniso_G_xx" in names else None
    b = np.asarray(b0_dir, float); b = b / np.linalg.norm(b)

    # a pose R is a rotation of the CANONICAL substrate frame: the stored walk is first turned into it
    # (F^T, RPK.md 4.2) and then by R -- the identity for a pack whose frame is the identity
    Qf_axis = pack.substrate_frame.T

    from .pose_device import pose_samples
    field_terms = None
    if Psi is not None:
        field_terms = (float(chi_iso) * float(B0), (float(chi_aniso) * float(B0) if (chi_aniso and i_a is not None) else 0.0), b,
                       Psi[:, names.index("iso_local")], iso_P6(Psi), (Psi[:, i_a:i_a + 6] if i_a is not None else None))
    run = current()
    _ph = (lambda name, **f: run.phase(name, **f)) if run is not None else (lambda name, **f: None)

    def response(R):
        """The ensemble signal of every measurement at every one of these poses: the sampling on the device it can
        use (:func:`pose_device.pose_samples`), the poses turned into the canonical frame first."""
        return pose_samples(R @ Qf_axis, Q, ew, norm, field=field_terms)

    # the phase the pose modulates, per measurement: the sampling band follows this, not a setting
    amp = np.linalg.norm(Q.reshape(n_w, n_meas, 9), axis=2)
    phi_amp = float(np.percentile(amp, 95)) if amp.size else 0.0
    if band is None:
        S_L = int(max(int(np.ceil(phi_amp)) + int(margin), 2))
    else:
        S_L = int(band[0]) if np.ndim(band) else int(band)
    if S_L > int(band_cap):
        raise ValueError(
            f"this acquisition sweeps {phi_amp:.1f} radians of phase on this pack, so its pose response "
            f"reaches order ~{S_L}, beyond the cap of {band_cap}. That is a real cost, not a setting: the "
            f"expansion is worth building to share one walk over many poses, and at this sharpness a direct "
            f"replay per pose (orientation=R) is the exact route for it.")
    S_N = S_L
    # `keep` may leave either index open with None, meaning "whatever the response carries"
    want_l, want_n = (None, None) if keep is None else (keep[0], keep[1])
    keep_l = S_L if want_l is None else min(int(want_l), S_L)
    keep_n = S_N if want_n is None else min(int(want_n), S_N)

    # sample beyond the retained band and project onto it, in blocks: a rule exact only for what is kept
    # folds everything above it into those coefficients (and differently at different frames)
    Rq, wq, _dirs, _rolls = so3.so3_quadrature(S_L + int(over), S_N + int(over))
    n_feat = so3.n_so3_coeffs(keep_l, keep_n)
    _ph("quadrature", n_nodes=int(Rq.shape[0]), S_L=int(S_L), keep_l=int(keep_l), keep_n=int(keep_n), n_feat=int(n_feat),
        phase_amplitude=phi_amp)
    coeffs = np.zeros((n_feat, n_meas), np.complex128)
    E_q = response(Rq)                                                     # every node's signal, one sampling
    for lo in range(0, Rq.shape[0], int(chunk)):                           # the projection, in blocks of nodes
        sl = slice(lo, min(lo + int(chunk), Rq.shape[0]))
        A = so3.so3_design(keep_l, Rq[sl], keep_n)
        coeffs += (A * wq[sl, None]).T @ E_q[sl]
    floor = 1.0 / np.sqrt(n_w)
    _ph("misfit")

    Rc, Ac = so3.haar_design(keep_l, keep_n, int(n_check), int(seed))
    if (keep_l, keep_n) == (S_L, S_N):
        # the retained band is the whole response: certify pointwise, worst case, off the grid
        misfit = np.abs(Ac @ coeffs - response(Rc)).max(axis=0)
    else:
        # only part of the response is retained, so a pointwise comparison is not the question. What has to
        # hold is that the retained coefficients are alias-free: refine the grid and require them to stand.
        Rf, wf, _d, _r = so3.so3_quadrature(S_L + 2 * int(over) + 1, S_N + 2 * int(over) + 1)
        fine = np.zeros_like(coeffs)
        E_f = response(Rf)
        for lo in range(0, Rf.shape[0], int(chunk)):
            sl = slice(lo, min(lo + int(chunk), Rf.shape[0]))
            A = so3.so3_design(keep_l, Rf[sl], keep_n)
            fine += (A * wf[sl, None]).T @ E_f[sl]
        misfit = np.abs(Ac @ (coeffs - fine)).max(axis=0)
    if misfit.max() > floor:
        msg = (
            f"this pack's pose response is not represented at (lmax, nmax) = ({keep_l}, {keep_n}): the worst "
            f"case away from the projection's own grid is {misfit.max():.4f} in signal units, against the "
            f"pack's Monte-Carlo floor of {floor:.4f}. The response's phase amplitude is {phi_amp:.1f} rad, "
            f"so it reaches about that order; retain more of it. Composing "
            f"here would return a plausible wrong number rather than a wrong-looking one.")
        if strict:
            raise ValueError(msg)
        import warnings
        warnings.warn(msg, UserWarning, stacklevel=3)
    return PoseResponse(coeffs.T, keep_l, keep_n, misfit, floor, phi_amp, Rq.shape[0] + Rc.shape[0])


_ANALYTIC_REFINEMENTS = 3
"""How often the analytic projection's grid is doubled before the expansion is refused: the off-grid check
(:func:`_off_grid_deviation`) fails, the grid doubles, and past this many refinements the form is refused by
name, its declared band contradicted."""

_ANALYTIC_CHECK_DIRECTIONS = 24
"""The fixed pseudo-random directions of the analytic projection's off-grid check, beside the encoding axes,
the zonal kernels' endpoints and gap midpoints, and the b-tensors' extremal directions."""

_ANALYTIC_MAX_DECLARED_BAND = 256
"""The highest declared angular band :func:`analytic_pose_response` computes: a form whose axis dependence needs
more orders than this is refused by name (its coefficients would cost more than the pack route's)."""

_ANALYTIC_CHECK_BAND = 16
"""How far above the computed band the independent check projection reaches (:func:`analytic_pose_response`):
its orders above the computed band MEASURE the content there, which the computed band cannot see."""


def _unique_rows(a):
    """``np.unique(a, axis=0, return_inverse=True)`` with the inverse read as 1-D. NumPy 2.0.0 returns the
    inverse with the input's shape -- ``(n, 1)`` for ``axis=0`` -- and reverted that in 2.0.1; every supported
    NumPy must read the same 1-D inverse, so it is flattened here rather than assumed."""
    rows, inverse = np.unique(a, axis=0, return_inverse=True)
    return rows, np.asarray(inverse).reshape(-1)


def analytic_pose_response(form, waveform, keep=None, *, over=8, tol=1e-8, l_cap=48):
    """Expand an axially symmetric compartment for composition with dispersed orientations.

    For a form declaring ``axially_symmetric_about_gradient = True``, collinear encodings give a zonal kernel
    per measurement, whose Funk--Hecke eigenvalues are integrated in one dimension. Other rows and forms
    use a product rule on the sphere. The projection resolves its own
    orders up to ``l_cap`` (or the ODF's band when that is lower) and retains the smallest band whose computed
    tail is below ``tol``. Each group of rows sharing an encoding axis is evaluated on a waveform restricted
    to those rows (:meth:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence.select`), so the cost is
    linear in the measurements, not quadratic.

    The error bound is NOT the gap between two quadrature rules: two grids can miss the same angular feature
    and their gap then reads zero while the signal is wrong.

    **The band limit is the form's to establish.** A black-box response sampled at finitely many poses cannot
    bound its own content between the samples: a smooth, even kernel with a narrow ring between every node of
    every rule passes any sampled test. So a form states, beside ``response``, the angular band its response
    is computed within -- ``angular_band(seq)`` returning ``(L, eps)``: ``L`` (an integer, or one per
    measurement) and ``eps >= 0`` such that for every pose the response, as a function of the substrate axis, is
    within ``eps`` (sup norm) of a spherical polynomial of degree at most ``L`` (``eps = 0`` for an exact
    polynomial). A form without it is refused by name, as is one whose band exceeds
    :data:`_ANALYTIC_MAX_DECLARED_BAND`. Given it, the rules here are exact on the polynomial part (the grid is
    sized to ``L``), the content above the retained band is computed rather than extrapolated, and the reported
    bound is

    * the computed tail -- the retained band's discarded orders up to ``L``, summed with the addition theorem's
      ``sqrt((2l+1)/4pi)`` amplitude, which bounds their contribution uniformly in direction;
    * the declared residual ``eps``, carried through the projection (``eps (1 + (lmax + 1)^2)``);
    * the content above the retained band up to the declared band, measured on an independent projection that
      reaches it (:data:`_ANALYTIC_CHECK_BAND` orders above the computed band at least).

    The form's own response is additionally re-evaluated at poses off the projection's grid (a fixed
    pseudo-random set of directions, every distinct encoding axis and its antipode, the zonal kernels'
    endpoints ``t = ±1`` and the midpoints between the grid's nodes, and the b-tensors' extremal directions)
    against the retained expansion, as a check on the declaration: a deviation beyond the bound means the form's
    declared band is wrong, and the expansion is refused naming it. That check can only contradict a
    declaration, never establish one.
    """
    if not hasattr(waveform, "select"):
        raise TypeError(f"analytic_pose_response evaluates row subsets of the acquisition and needs a "
                        f"ScannerSequence (one with .select), got {type(waveform).__name__}")
    keep_l, keep_n = (None, None) if keep is None else keep
    nmax = 0 if keep_n is None else int(keep_n)
    limit = int(l_cap) if keep_l is None else min(int(keep_l), int(l_cap))
    G = np.asarray(waveform.G_eff, np.float64)
    rows = np.arange(G.shape[0])
    axis = G[rows, np.argmax(np.linalg.norm(G, axis=-1), axis=1)]
    norm = np.linalg.norm(axis, axis=1)
    axis[norm == 0] = (0.0, 0.0, 1.0)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    zonal = np.zeros(rows.size, dtype=bool)
    if getattr(form, "axially_symmetric_about_gradient", None) is True:
        along = np.einsum("mtj,mj->mt", G, axis)
        residual = G - along[..., None] * axis[:, None, :]
        zonal = np.linalg.norm(residual, axis=-1).max(axis=1) <= 1e-12 * norm
    unbounded_above = keep_l is None or limit < int(keep_l)
    band, eps = _declared_band(form, waveform, G.shape[0])
    band_top = int(band.max())
    limit_ind = max(limit + _ANALYTIC_CHECK_BAND, band_top)
    block_max = np.sqrt((2 * np.arange(limit_ind + 1) + 1) / (4 * np.pi))[:, None]

    def amplitudes(sh, band):
        return block_max[:band + 1] * np.stack([np.linalg.norm(sh[:, harmonics.sh_block(l, True)], axis=1)
                                                for l in range(band + 1)])

    # the grid the coefficients are read on: a rule with n nodes is exact to degree 2n - 1, and the products read
    # are the declared polynomial (degree band_top) against the orders up to limit
    over_now = max(int(over) + 8, (band_top - limit) // 2 + 2)
    for attempt in range(_ANALYTIC_REFINEMENTS + 1):
        sh = _analytic_sh(form, waveform, axis, zonal, limit, over_now)
        sh_ind = _analytic_sh(form, waveform, axis, zonal, limit_ind, over_now)
        order_bounds = amplitudes(sh, limit)
        tail = np.vstack((np.cumsum(order_bounds[:0:-1], axis=0)[::-1], np.zeros(G.shape[0])))
        first_order = min(4, limit) if keep_l is None else 0
        lmax = max(first_order, int(np.argmax(np.all(tail <= tol, axis=1))))
        if unbounded_above:
            edge = order_bounds[max(1, limit - 1):]
            if np.any(edge.sum(axis=0) > tol):
                raise ValueError(f"the analytic pose response of {form!r} still has a tail at order {limit}; "
                                 f"raise l_cap")
        above = _measured_tail(amplitudes(sh_ind, limit_ind), limit)
        nodes = _r_so3.leggauss(limit + over_now + 1)[0]
        dev = _off_grid_deviation(form, waveform, sh[:, :(lmax + 1) ** 2], lmax, axis, zonal, nodes)
        bound = tail[lmax] + above + eps * (1.0 + (lmax + 1) ** 2)
        if np.all(dev <= bound + tol):
            break
        if attempt == _ANALYTIC_REFINEMENTS:
            raise ValueError(
                f"the analytic pose response of {form!r} departs from its expansion off the projection's grid by "
                f"{float(np.max(dev)):.4g} against a bound of {float(np.max(bound + tol)):.4g}, which its declared "
                f"angular band (angular_band -> L = {band_top}, eps = {eps:.3g}) does not allow: the declaration "
                f"is wrong, or the response has a feature the grid cannot resolve at order {limit} (the grid was "
                f"already refined {attempt} times). Composing here would return a plausible wrong number "
                f"rather than a wrong-looking one.")
        over_now *= 2
    coeffs = _r_so3._lift_axis_sh(sh[:, :(lmax + 1) ** 2], lmax, nmax) / (4 * np.pi)
    out = PoseResponse(coeffs, lmax, nmax, bound + dev, 0.0, 0.0, 0)
    out.route = "analytic"
    return out


def _declared_band(form, waveform, n_meas):
    """The angular band the form states for ``waveform`` (``angular_band``, see :func:`analytic_pose_response`):
    ``(L, eps)`` with ``L`` an ``(n_meas,)`` integer array and ``eps`` the largest residual, validated. A form
    that does not state one, or states one that is not a finite non-negative residual with a non-negative
    integer band within :data:`_ANALYTIC_MAX_DECLARED_BAND`, is refused by name: the band cannot be established
    from samples of the response."""
    name = type(form).__name__
    declare = getattr(form, "angular_band", None)
    if not callable(declare):
        raise ValueError(
            f"the analytic pose response of {name} needs its angular band limit, which is not established: the form "
            f"has no angular_band(seq) -> (L, eps) stating the degree L of a spherical polynomial its response "
            f"stays within eps of, and a band limit cannot be read from samples of the response (a narrow feature "
            f"between the samples is invisible to them, and the expansion would silently return a wrong number)")
    L, eps = declare(waveform)
    L = np.broadcast_to(np.asarray(L), (n_meas,))
    eps = float(eps)
    if not np.issubdtype(L.dtype, np.integer) or np.any(L < 0) or not np.isfinite(eps) or eps < 0.0:
        raise ValueError(f"{name}.angular_band returned (L, eps) = ({L!r}, {eps!r}): L is a non-negative integer "
                         f"(one, or one per measurement) and eps a finite non-negative residual")
    if int(L.max()) > _ANALYTIC_MAX_DECLARED_BAND:
        raise ValueError(f"{name} declares an angular band of {int(L.max())}, past the {_ANALYTIC_MAX_DECLARED_BAND} "
                         f"orders the analytic pose projection computes; its response is not expanded here")
    return L.astype(np.int64), eps


def _measured_tail(order_bounds_ind, limit):
    """The bound on the kernel's content above the computed band, per measurement: the sum of the order
    amplitudes of the independent projection from ``limit + 1`` to its top order, which reaches the declared band,
    above which the polynomial part has nothing (its residual is carried by the caller)."""
    n_meas = order_bounds_ind.shape[1]
    return order_bounds_ind[limit + 1:].sum(axis=0) if order_bounds_ind.shape[0] > limit + 1 else np.zeros(n_meas)


def _off_grid_deviation(form, waveform, sh_ret, lmax, axis, zonal, nodes):
    """Per measurement, the largest departure between the form's own response and the retained expansion,
    re-evaluated at poses off the projection's grid: a fixed pseudo-random set of directions (evaluated on
    the whole acquisition), every distinct encoding axis and its antipode, for the zonal rows the kernel's
    endpoints ``t = ±1`` and the midpoints between the grid's nodes (evaluated on the group's rows), and for
    the other rows the b-tensor's extremal directions (evaluated on the row alone). ``sh_ret`` is the
    retained expansion ``(n_meas, (lmax+1)^2)`` in the full real SH layout; ``nodes`` the zonal grid's.
    """
    n_meas = axis.shape[0]
    dev = np.zeros(n_meas)

    def check(u, rows, sub):
        u = np.asarray(u, np.float64).reshape(-1, 3)
        E = np.stack([np.asarray(form.response(sub, pose=_r_so3.rotation_of(x))).reshape(-1) for x in u])
        Y = harmonics.real_sh(lmax, u, full=True)
        dev[rows] = np.maximum(dev[rows], np.abs(E - Y @ sh_ret[rows].T).max(axis=0))

    rng = np.random.default_rng(0)
    d = rng.normal(size=(_ANALYTIC_CHECK_DIRECTIONS, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    check(d, np.arange(n_meas), waveform)

    directions, groups = _unique_rows(np.column_stack((axis, zonal)))
    points = np.concatenate(([-1.0], nodes, [1.0]))
    t_check = np.concatenate(([-1.0], 0.5 * (points[:-1] + points[1:]), [1.0]))
    btensor = np.asarray(waveform.btensor(), np.float64) if not zonal.all() else None
    for g, direction in enumerate(directions):
        a = direction[:3]
        rows = np.flatnonzero(groups == g)
        sub = waveform.select(rows) if rows.size < n_meas else waveform
        if zonal[rows[0]]:
            R = _r_so3.rotation_of(a)
            u = np.stack([R @ np.array([np.sqrt(max(1.0 - t * t, 0.0)), 0.0, t]) for t in t_check])
            check(u, rows, sub)
        else:
            check(np.stack([a, -a]), rows, sub)
            for m in rows:
                _w, V = np.linalg.eigh(btensor[m])
                check(np.concatenate([V.T, -V.T]), np.array([m]), waveform.select([m]))
    return dev


def _analytic_sh(form, waveform, axes, zonal, lmax, over):
    """Project the compartment onto full real SH using one-dimensional rules for zonal rows.

    Each group of rows sharing an encoding axis is evaluated on a waveform restricted to those rows
    (:meth:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence.select`): the other rows' responses at
    these poses are not needed, and evaluating the whole acquisition once per node and direction and then
    slicing costs quadratically many row evaluations.
    """
    n = lmax + over + 1
    n_meas = len(axes)
    sh = np.zeros((n_meas, (lmax + 1) ** 2), np.complex128)
    if zonal.any():
        nodes, weights = _r_so3.leggauss(n)
        polar = np.column_stack((np.sqrt(1 - nodes ** 2), np.zeros(n), nodes))
        directions, groups = _unique_rows(axes[zonal])
        for group, direction in enumerate(directions):
            rows = np.flatnonzero(zonal)[groups == group]
            sub = waveform.select(rows) if rows.size < n_meas else waveform
            values = np.stack([np.asarray(form.response(sub, pose=_r_so3.rotation_of(u))).reshape(-1)
                               for u in polar @ _r_so3.rotation_of(direction).T])
            eigen = _r_so3.zonal_eigenvalues(nodes, weights, values, range(lmax + 1))
            Y = harmonics.real_sh(lmax, direction[None, :], full=True)[0]
            sh[rows] = np.repeat(eigen.T, 2 * np.arange(lmax + 1) + 1, axis=1) * Y
    if not zonal.all():
        rows = np.flatnonzero(~zonal)
        sub = waveform.select(rows) if rows.size < n_meas else waveform
        sh[rows] = _analytic_spherical_sh(form, sub, n, lmax)
    return sh


def _analytic_spherical_sh(form, waveform, n, lmax):
    """Project with Gauss–Legendre latitudes and uniform longitudes, factoring the longitude sum by order."""
    n_phi = 2 * n
    dirs, _ = _r_so3.sphere_quadrature(n, n_phi)
    rings = dirs.reshape(n, n_phi, 3)
    _, weights = _r_so3.leggauss(n)
    meridian = harmonics.real_sh(lmax, rings[:, 0], full=True)
    phi = np.arange(n_phi) * (2 * np.pi / n_phi)
    about_z = np.broadcast_to(np.eye(3), (n_phi, 3, 3)).copy()
    about_z[:, 0, 0] = about_z[:, 1, 1] = np.cos(phi)
    about_z[:, 1, 0] = np.sin(phi)
    about_z[:, 0, 1] = -about_z[:, 1, 0]
    orders = np.arange(1, lmax + 1)
    moments = np.empty((n, 2 * lmax + 1, waveform.n_meas), dtype=np.complex128)
    for j, ring in enumerate(rings):
        # Conjugating the meridian rotation preserves rotation_of's pose convention around the ring.
        poses = about_z @ _r_so3.rotation_of(ring[0]) @ about_z.swapaxes(1, 2)
        values = np.stack([np.asarray(form.response(waveform, pose=pose)).reshape(-1) for pose in poses])
        modes = np.fft.fft(values, axis=0, norm="forward")
        # Both signed frequencies are needed because the response can be complex.
        moments[j, lmax] = modes[0]
        moments[j, lmax + orders] = (modes[orders] + modes[-orders]) / 2
        moments[j, lmax - orders] = (modes[-orders] - modes[orders]) / (2j)
    moments *= (2 * np.pi * weights)[:, None, None]
    sh = np.empty((waveform.n_meas, (lmax + 1) ** 2), dtype=np.complex128)
    for l in range(lmax + 1):
        block = harmonics.sh_block(l, True)
        # At longitude zero the cosine basis gives the latitude factor for both signs of m.
        latitude = meridian[:, l * l + l + np.abs(np.arange(-l, l + 1))]
        sh[:, block] = np.einsum("tmf,tm->fm", moments[:, lmax - l:lmax + l + 1], latitude)
    return sh


TORCH_GROUPS = 128
"""Groups the torch route of the closed form contracts per pass over the walkers (dmrai-lab/dmipy-sim#603): each pass's
bodies (``(groups, R, n_f)`` complex128, a gigabyte at the brain's orders) stay on the device until the lab side
reads their couplings, and the host's lab-side loop runs once per pass."""


SHELL_RTOL = 1e-3
"""Rows are one shape when their waveforms over their amplitudes agree to this fraction of the largest
(:func:`_background_bodies`); how far each departs is then bounded and added to its misfit."""


SHELL_SERIES_TOL = 1e-14
"""Where a shell's amplitude series (:func:`_background_bodies`) is cut: the largest next term
``|c_lk| x^{l+2k}`` at the shell's largest phase ``x``, far below the closed form's own band tolerance."""


SHELL_SERIES_MAX_PHASE = 10.0
"""The largest phase (radians) a shell's amplitude series is summed at: its terms grow to about ``e^x / 2 x``
before they cancel, about a thousand at 10, so the sum keeps some thirteen of float64's sixteen digits."""


def _factor_channels(L_f, L_b):
    """The channels of the factor a gradient's plane wave is coupled to in the closed form with a magnet's own
    gradient (:func:`_closed_with_background`): ``(channels, n_cols, K_fb)``, each channel ``(Lambda,
    its columns in the factor, its kind)``. Without a field (``L_f`` None) a channel is the background's order
    ``l2`` itself (kind ``("b", l2)``); with one it is an order ``Lambda`` the field's order ``l'`` and the
    background's ``l2`` couple into (kind ``("fb", l', l2)``, ``K_fb[(l', l2)]`` the real coupling tables)."""
    from . import so3
    if L_f is None:
        return [(l2, harmonics.sh_block(l2, True), ("b", l2)) for l2 in range(L_b + 1)], (L_b + 1) ** 2, {}
    channels, n_cols, K_fb = [], 0, {}
    for lp in range(L_f + 1):
        for l2 in range(L_b + 1):
            K_fb[(lp, l2)] = so3.coupling(lp, l2)
            for Lam in range(abs(lp - l2), lp + l2 + 1):
                channels.append((Lam, slice(n_cols, n_cols + 2 * Lam + 1), ("fb", lp, l2)))
                n_cols += 2 * Lam + 1
    return channels, n_cols, K_fb


def _factor_of(J, Y_n, F_sh, K_fb_conj, channels, L_b, n_cols, new):
    """The per-walker factor ``(n_w, n_cols)`` complex of a magnet's own gradient (with the field's coupled in): the
    background's columns ``4 pi i^l2 j_l2(|g0| |n_w|) Y_l2(n^_w)`` from ``J`` ``(L_b+1, n_w)`` and ``Y_n`` ``(n_w,
    (L_b+1)^2)``, then, with a field (``F_sh`` ``(n_w, (L_f+1)^2)``, ``K_fb_conj`` the conjugated coupling tables of
    :func:`_factor_channels`), every channel's coupling of the field's harmonics with them walker by walker. ``new``
    allocates on the route's device."""
    from . import so3
    n_w = J.shape[1]
    Fb = new((n_w, (L_b + 1) ** 2))
    for l2 in range(L_b + 1):
        b2 = harmonics.sh_block(l2, True)
        Fb[:, b2] = _r_so3.rayleigh_body(J[l2][:, None], Y_n[:, b2], _r_so3.rayleigh_gain(l2))
    if F_sh is None:
        return Fb
    F = new((n_w, n_cols))
    for (lp, l2), Kc in K_fb_conj.items():
        prod = (F_sh[:, harmonics.sh_block(lp, True)][:, :, None] * Fb[:, harmonics.sh_block(l2, True)][:, None, :]).reshape(n_w, -1)
        for Lam, cols, ch in channels:
            if ch[1:] == (lp, l2):
                F[:, cols] = prod @ Kc[Lam]
    return F


def _factor_lab(channels, Y_u, Yb, K_fb):
    """The lab side of every channel of :func:`_factor_channels`, ``[(n_u, 2 Lambda + 1)]`` in channel order: the
    background directions' harmonics ``Y_u`` ``(n_u, (L_b+1)^2)`` alone, or coupled with the field direction's ``Yb``
    ``((L_f+1)^2,)`` by the tables ``K_fb``."""
    from . import so3
    lam = []
    for Lam, _cols, ch in channels:
        if ch[0] == "b":
            lam.append(Y_u[:, harmonics.sh_block(ch[1], True)])
        else:
            _, lp, l2 = ch
            pair = (Yb[harmonics.sh_block(lp, True)][None, :, None] * Y_u[:, None, harmonics.sh_block(l2, True)]).reshape(Y_u.shape[0], -1)
            lam.append(pair @ K_fb[(lp, l2)][Lam])
    return lam


def _coupling_tables(l_used, Lam_max, keep_l, keep_n):
    """``(offs, tables)``: where each coupled order ``Lc`` starts in a :class:`PoseResponse`'s coefficients, and per
    gradient order ``l`` and factor order ``Lambda`` the coupled orders ``Ls`` they reach within ``keep_l`` with
    their real coupling tables on the lab index (``K_lab3`` ``(2l+1, 2Lambda+1, sum 2Lc+1)``) and on the body
    index restricted to ``|n| <= keep_n`` (``K_body`` ``((2l+1)(2Lambda+1), sum 2kk+1)``), and each ``Lc``'s slices
    of the two: ``tables[(l, Lambda)] = (Ls, K_lab3, K_body, lab_sl, body_sl)``."""
    from . import so3
    offs, off = {}, 0
    for Lc in range(keep_l + 1):
        offs[Lc] = off; off += (2 * Lc + 1) * (2 * (so3._n_cols(Lc, keep_n) // 2) + 1)
    tables = {}
    for l in l_used:
        for Lam in range(Lam_max + 1):
            Ls = [Lc for Lc in range(abs(l - Lam), min(l + Lam, keep_l) + 1)]
            if not Ls:
                continue
            K = so3.coupling(l, Lam)
            K_lab = np.concatenate([K[Lc] for Lc in Ls], axis=1)                        # ((2l+1)(2Lam+1), sum 2Lc+1)
            K_body = np.concatenate([K[Lc].conj()[:, Lc - so3._n_cols(Lc, keep_n) // 2:Lc + so3._n_cols(Lc, keep_n) // 2 + 1]
                                     for Lc in Ls], axis=1)                               # ((2l+1)(2Lam+1), sum 2kk+1)
            lab_sl, body_sl, o1, o2 = {}, {}, 0, 0
            for Lc in Ls:
                kk = so3._n_cols(Lc, keep_n) // 2
                lab_sl[Lc] = slice(o1, o1 + 2 * Lc + 1); o1 += 2 * Lc + 1
                body_sl[Lc] = slice(o2, o2 + 2 * kk + 1); o2 += 2 * kk + 1
            tables[(l, Lam)] = (Ls, K_lab.reshape(2 * l + 1, 2 * Lam + 1, -1), K_body, lab_sl, body_sl)
    return offs, tables


def _background_of(waveform):
    """The magnet's own gradient in an acquisition, as the pose expansion separates it: ``(g0 (n_meas, 3), gate
    (n_t,))`` float64 on the waveform's grid, or ``None`` when the acquisition carries none (no
    :meth:`~dmipy_replay.acquisition.scanner_sequence.ScannerSequence.with_background_gradient`, or a zero one).

    ``g0`` is what the physical gradient is wherever the coils play nothing: the magnet's gradient together with
    the concomitant field that gradient carries on its own, which is constant in time as the magnet's is (a
    machine's Maxwell term is quadratic in the whole gradient, so its ``g0``-only part rides with ``g0``). A
    measurement whose coils are on at every sample keeps the recorded ``background_gradient``, and the constant
    Maxwell part is then left to the encoding's residual. ``gate`` is the acquisition's effective gate, through
    which ``g0`` accrues: the effective gradient is the encoding plus ``g0 gate``."""
    if waveform.background_gradient is None:
        return None
    g0 = np.broadcast_to(np.asarray(waveform.background_gradient, np.float64).reshape(-1, 3), (waveform.n_meas, 3)).copy()
    G = np.asarray(waveform.G, np.float64)
    played = np.asarray(waveform.played_gradient, np.float64)
    off = np.all(played == 0.0, axis=2)                                    # (n_meas, n_t): the coils play nothing
    n_off = off.sum(axis=1)
    some = n_off > 0
    g0[some] = np.einsum("mt,mtc->mc", off[some].astype(np.float64), G[some]) / n_off[some, None]
    if not np.any(g0):
        return None
    return g0, np.asarray(waveform.effective_gate, np.float64)


def _group_waveforms(s, rtol=1e-5):
    """Group rows of ``s (n, n_t)`` that are the same waveform to ``rtol`` of the largest amplitude: ``(group (n,),
    first (n_grp,))``. A tolerance, not a rounding, so two rows a rounding boundary apart stay together. Greedy in
    row order: the first ungrouped row opens a group and takes every ungrouped row within the tolerance of it.

    A row within ``tol`` of row ``i`` everywhere has its projection on a fixed vector ``v`` within ``tol |v|_1`` of
    row ``i``'s, so the rows are sorted once by such a projection and each row's exact test runs on the window of
    the sorted order that condition leaves (#605): the same groups, at the cost of the candidates instead of every
    row per group. ``v`` is a fixed pseudo-random vector with ``|v|_1 = 1`` -- a constant one would not separate
    waveforms of zero mean, which a refocused encoding is -- and the window is widened by the projections' own
    rounding."""
    s = np.asarray(s, np.float64)
    scale = float(np.abs(s).max()) or 1.0
    tol = rtol * scale
    n, n_t = s.shape
    v = np.random.default_rng(0).uniform(-1.0, 1.0, n_t)
    v /= np.abs(v).sum()
    p = s @ v
    order = np.argsort(p, kind="stable"); p_sorted = p[order]
    win = tol + 4.0 * n_t * np.finfo(np.float64).eps * scale               # the projection's rounding, generously
    group = np.full(n, -1, np.int64)
    first = []
    for i in range(n):
        if group[i] >= 0:
            continue
        cand = order[np.searchsorted(p_sorted, p[i] - win, side="left"):np.searchsorted(p_sorted, p[i] + win, side="right")]
        cand = cand[group[cand] < 0]
        same = cand[np.abs(s[cand] - s[i]).max(axis=1) <= tol]
        group[same] = len(first)
        first.append(i)
    return group, np.asarray(first, np.int64)


def _field_factor_inputs(P, waveform):
    """What the closed-form pose expansion's field factor (:func:`_field_quadratic`) is a function of,
    as a hashable key: ``None`` with no field, else the field's strength and direction, the tissue's chi, the gate
    the field accrues through (:func:`~dmipy_replay.replay._replay_kernel.field_gate`'s input) on its grid, and the
    pack grid and windows it is read onto. Two acquisitions with equal keys have one field factor."""
    if P["B0"] is None:
        return None
    gate = waveform.effective_gate if waveform.gate is None else waveform.gate
    return (float(P["B0"]), tuple(float(x) for x in np.asarray(P["b0_dir"], np.float64)), float(P["chi_iso"]),
            float(P["chi_aniso"] or 0.0), np.ascontiguousarray(gate, np.float64).tobytes(), float(waveform.dt),
            float(P["dt"]), tuple((float(t0), float(T_s)) for _seg, t0, T_s in P["windows"]))
