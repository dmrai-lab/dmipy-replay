"""Make ``isolated_lumen.rpk``: a real writer-made pack of ONE isolated myelinated cylinder (lumen, sheath, extra),
the pack the field-scope tests classify end to end.

It is made by the writer's normal assembly path — ``dmipy_sim.engine.core._walk_geometry`` with the closed-form
``HollowCylinderField.of(geometry)`` as the field basis, then ``dmipy_sim.replay.bank.build_replay_pack(out_path=)`` —
so the field source record inside it (``compression.channels.susceptibility_grid.source``) is exactly what the writer
declares for a hollow cylinder without transverse images: ``summation: "none"``, ``L: null``,
``periodic: [false, false, false]``. Nothing in the record is typed by hand.

Writer: dmipy-sim at commit 63d903c682025e3634154d63212e0ea5cbd5a3ac (public). Run with that checkout importable (and
its jax), the reader's checkout on the path for the envelope:

    JAX_PLATFORMS=cpu PYTHONPATH=<dmipy-sim checkout>:<this checkout> python tests/data/make_isolated_lumen_pack.py OUT

writes ``OUT/isolated_lumen.rpk`` and prints its sha256. The reader's tests open the committed file and check the
sha256; nothing here runs at test time. The walk (240 walkers, 0.5 ms, two 0.25 ms storage windows, seed 3) is small
and its walkers start in all three pools by volume, so the lumen holds a few tens of them. The walk's arrays are the same on
each run; the file's bytes are not (the certificate array records the pilot's wall-clock seconds), so the committed file
is the fixture and its sha256 is the pin.
"""
import sys
from hashlib import sha256
from pathlib import Path

D = 2e-9                       # m^2/s, every mobile pool
H = 6.25e-5                    # s, the field read interval
K_FIELD = 4                    # field band
K_POSITION = 3                 # position band
N_WALKERS = 240
SEED = 3
INNER, OUTER = 2e-6, 3e-6      # m


def make(out_path):
    import dmipy_sim as d
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.compression import certificate_settings
    import dmipy_replay as dr
    from dmipy_sim.engine.accumulate import spec_chi_scale

    geometry = d.MyelinatedCylinder(INNER, OUTER, (0, 0, 1), compartments=d.Compartments(
        intra=d.Pool(D=D), extra=d.Pool(D=D), myelin=d.Pool(D=0.0)))
    env = dr.envelope_of("connectom", B0_list=(7.0,), chi_max=spec_chi_scale(geometry.spec), rho2_max=1e-5)
    walk = _walk_geometry(N_WALKERS, D, geometry, 8 * H, H, field_basis=HollowCylinderField.of(geometry),
                          K_c3=K_FIELD, field_read_interval=H, K=K_POSITION, envelope=certificate_settings(env),
                          f_band=float(env.band_hz), window_T=4 * H, seed=SEED, require_gpu=False)
    build_replay_pack(walk, id="isolated-lumen-fixture", license="CC0-1.0", citation="test fixture", envelope=env,
                      out_path=str(out_path))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    make(out / "isolated_lumen.rpk")
    print(sha256((out / "isolated_lumen.rpk").read_bytes()).hexdigest(), "isolated_lumen.rpk")
