"""Make ``field_scope_oracle.npz``: the small per-walker field fixture of ``tests/test_field_scope.py``.

The fixture isolates the field-scope rule from storage noise and sampling ambiguity. It holds, per walker, a phase
vector ``M`` ``(n_w, 3)``, a susceptibility-field phase ``Phi`` ``(n_w,)`` and a compartment label, constructed so
that each compartment's walker ensemble is EXACTLY symmetric under rotations about z: every base walker's phase
vector is replicated over a dense ring of azimuths about z, so the ensemble mean of any per-walker function of ``M``
alone is exactly orbit-invariant.

Three compartments model the compartments of a myelinated fibre:

* ``intra`` (label 0) — intra-axonal water in the lumen: the field is UNIFORM there, so every walker carries the
  same field phase ``Phi0``. The naive read and the diffusion-only rotated read then agree to roundoff: zero bias.
* ``myelin`` (label 1) and ``extra`` (label 2) — the sheath and the outside water: the field varies as
  ``cos 2(alpha)`` around the fibre, so each walker's field phase is ``A cos(2 alpha_w + phi0)`` at its own azimuth
  ``alpha_w``, correlated with its phase vector's orientation. The diffusion-only rotated read then carries the
  gradient x field cross-term bias, exactly computable by dense azimuth quadrature.

The declaration ``{"intra": "uniform", "myelin": "varying", "extra": "varying"}`` travels with the fixture (in
``declaration``) — the scopes the pack-level declaration gives the same compartments of a real hollow-cylinder pack.

    python tests/data/make_field_scope_oracle.py

writes the ``.npz`` beside this script and prints its sha256. Reader tests open the committed file and check the
sha256; nothing here is read at test run time.
"""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SEED = 20260121
BASE_PER_COMPARTMENT = 96          # base walkers per compartment
RING = 64                          # azimuth copies per base walker (aliasing error ~ J_64(|M|) < 1e-80)
RADII = (2.5, 5.0)                 # base phase-vector magnitudes (rad)
PHI0 = 0.7                         # the uniform compartment's field phase (rad)
VARYING = {1: (2.2, 0.0), 2: (1.8, 0.3)}     # compartment label -> (A, phi0) of A cos(2 alpha + phi0)
THETA = np.pi / 2                  # the read direction's polar angle from z (rad)
DIRECTION = (np.sin(THETA), 0.0, np.cos(THETA))

DECLARATION = {"intra": "uniform", "myelin": "varying", "extra": "varying"}
LABELS = {"intra": 0, "myelin": 1, "extra": 2}


def rotation_about_z(alpha):
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def build():
    rng = np.random.default_rng(SEED)
    M, Phi, comp = [], [], []
    for name, label in LABELS.items():
        for _ in range(BASE_PER_COMPARTMENT):
            v = rng.normal(size=3)
            v = v / np.linalg.norm(v) * rng.uniform(*RADII)
            beta = float(np.arctan2(v[1], v[0]))          # the base walker's transverse azimuth
            for k in range(RING):
                alpha = 2.0 * np.pi * k / RING
                M.append(rotation_about_z(alpha) @ v)
                if name == "intra":
                    Phi.append(PHI0)
                else:
                    A, phi0 = VARYING[label]
                    Phi.append(A * np.cos(2.0 * (alpha + beta) + phi0))
                comp.append(label)
    declaration = {
        "scopes": DECLARATION,
        "labels": LABELS,
        "construction": ("each base walker's phase vector replicated over a dense azimuth ring about z; "
                         "intra carries one constant field phase, myelin and extra carry A cos(2 alpha + phi0) "
                         "at the copy's own azimuth"),
        "seed": SEED,
        "base_per_compartment": BASE_PER_COMPARTMENT,
        "ring": RING,
        "radii": list(RADII),
        "phi0_uniform": PHI0,
        "varying": {str(k): list(v) for k, v in VARYING.items()},
        "read": {"direction": list(DIRECTION), "theta": THETA},
    }
    return (np.asarray(M, np.float64), np.asarray(Phi, np.float64), np.asarray(comp, np.int8),
            json.dumps(declaration, sort_keys=True))


def main():
    M, Phi, comp, declaration = build()
    out = HERE / "field_scope_oracle.npz"
    np.savez_compressed(out, M=M, Phi=Phi, compartment=comp, declaration=declaration)
    digest = sha256(out.read_bytes()).hexdigest()
    print(f"{digest}  {out.name}  n_w={M.shape[0]}")


if __name__ == "__main__":
    main()
