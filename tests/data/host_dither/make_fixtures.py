"""Make the fixtures of ``tests/test_host_dither.py``: replay packs whose host positions and field are stored with
subtractive dither (``host_dither/1``) and whose field declares linked channels (``linked_channels/1``), each built by
the WRITER's own path, ``dmipy_sim.replay.bank.build_replay_pack(..., host_dither=, link_field=, out_path=)``, with the
writer's reference decodes beside them.

usage: ``python tests/data/host_dither/make_fixtures.py WRITER_CHECKOUT``.
To record the plain read, run ``python tests/data/host_dither/make_fixtures.py golden MAIN_READER_CHECKOUT``
with a clean checkout of the reader on main before the two features.

``WRITER_CHECKOUT`` is a checkout of dmipy-sim at the revision that writes the format (the packs state it in
``provenance.code.commit``), with dmipy-sim installed from it and the dmipy-replay its CI pins. Nothing here is read by
the tests at run time: the tests open the files this writes and check them against ``SHA256SUMS``.

The walks' substrate spec names the cell by its constructor's family name, which stays out of public files; each walk is
handed to the writer with that spec's ``id`` replaced by :data:`PUBLIC_ID` and the constructor dropped from its
``provenance`` (:func:`public_label`), nothing else changed. The builds of a relabelled and an original walk are asserted
to hold the same tensors, byte for byte, and to differ in ``substrate`` alone. Every tensor is
reproduced exactly by a second run; ``t3_cell.rpk``'s header states the writer's wall time of its field pilot
(``susc_field_basis.read.pilot_seconds``), so its sha256 differs from run to run.

What it writes (beside this script):

- ``cell_dither_linked.rpk``, ``cell_dither_6ch.rpk``, ``cell_plain.rpk``, ``lumen_dither_linked.rpk``,
  ``cell_dither_linked_native8.rpk``: the writer's reader packs (its ``tests/data/host_dither/make_fixtures.py``,
  ``READER_PACKS``) from its committed 64-walker walks of a periodic cell of four z-aligned myelinated cylinders, two
  storage windows each. ``cell_dither_6ch`` stores the six field channels of the same walk; ``cell_plain`` stores it as
  the writer did before the dither existed; ``lumen_dither_linked`` links ``aniso_G_xy`` only.
- ``cell_linked.rpk``: the same walk by the same build, linked and NOT dithered (``linked_channels/1`` alone).
- ``t3_cell.rpk``: a fresh walk of the same cell with 4,096 walkers (the writer's test walk, ``run_walk``), dithered and
  linked, in 3-bit position and field containers, certified to ``chi_max`` = 4e-4 so that a read at B0 = 7 T reaches an
  attenuation near the 0.95 floor (the Monte-Carlo test needs one far enough from 1 to see).
- ``reference.npz``: the writer's reference decodes (``host_dither.decode_field``, ``read_positions``) of every reader
  pack and window, ``{name}_w{window}_field`` ``(n, 12, K)`` and ``{name}_w{window}_pos`` ``(n, K + 2, 3)``; the float
  coefficients (float32, as the walks hold them) of the three walks (``cell_walk``, ``lumen_walk``, ``t3_walk``), the
  field ``{walk}_field`` ``(n, windows, 12, K_c3)`` and the positions ``{walk}_pos`` ``(n, windows, K + 2, 3)`` (the
  walk's own bands); the 13 directions of the writer's field certificate
  (``field_directions``); and the writer's ``field_attenuation`` of ``t3_cell`` at the read ``t3_read`` states
  (``t3_attenuation``, with the gate's projection ``t3_g`` and the stored channels' effective weights ``t3_W_eff``).
- ``t3_read.json``: that read (B0, its direction, chi_iso, chi_aniso and the sequence).
- ``plain_golden.json`` (the ``golden`` command): main's decoded positions, field coefficients and quantisation
  steps for each window of ``cell_plain``, plus its gradient and field replay signals.
- ``SHA256SUMS``: the sha256 of every file above.

``python tests/data/host_dither/make_fixtures.py strong WRITER_CHECKOUT`` (the same writer) adds the strong-gradient
position fixture and its lines of ``SHA256SUMS``, leaving every other file as it is:

- ``pos_strong.rpk``: a fresh 4,096-walker walk of the same cell (:data:`STRONG`: the settings of the writer's test walk,
  ``run_walk``, over two storage windows of 1 ms with 6 position bands), dithered and linked, its positions in a 3-bit
  container, under an envelope whose ``G_max`` admits the read ``pos_strong_read.json`` states: a PGSE at 11.9 T/m
  whose position attenuation is 0.97 or below, so that a read that omits the position correction is off by more than
  its Monte-Carlo error (at the T3 walk's G_max the attenuation is 1 - 4e-7).
- ``pos_strong_float.npz``: the walk's float position coefficients (``pos`` ``(n, windows, K + 2, 3)``, float32, as
  the walk holds them).
- ``pos_strong_read.json``: that read.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np

HERE = Path(__file__).resolve().parent

#: the writer's reader packs (its make_fixtures.READER_PACKS), copied here under the same names
WRITER_PACKS = ("cell_dither_linked", "cell_dither_6ch", "cell_plain", "lumen_dither_linked", "cell_dither_linked_native8")
#: one more by its maker's build: name -> (walk, build, host_dither, link_field); linked without dither
EXTRA_PACKS = {"cell_linked": ("cell_walk", "derived", False, True)}
READER_PACKS = WRITER_PACKS + tuple(EXTRA_PACKS)
#: the Monte-Carlo pack: walkers, the walk's seed, its containers and the susceptibility scale it is certified to
T3 = dict(n=4096, seed=17, field_container=((4, 3),), position_container=((2, 3),), chi_max=4e-4)
#: the T3 read: a spin echo without gradients, B0 along (1, 1, 0) / sqrt(2) and chi_aniso = -3 chi_iso, where a linked
#: pair's f W_link is half of W_src and of the opposite sign
T3_READ = dict(B0=7.0, b0_dir=[2 ** -0.5, 2 ** -0.5, 0.0], chi_iso=7e-5, chi_aniso=-2.1e-4,
               pgse=dict(directions=[[1.0, 0.0, 0.0]], delta=5e-5, Delta=2e-4, bvalues=[0.0]))


#: the strong-gradient position pack: walkers, seed, storage window (s), position bands, container, envelope G_max
STRONG = dict(n=4096, seed=17, window_T=1e-3, K=6, position_container=((6, 3),), field_container=((4, 3),), G_max=12.0,
              chi_max=4e-4)
#: its read: one PGSE row along x at 0.99 G_max, lobes of 0.4 ms 0.55 ms apart (TE 1.07 ms: both windows)
STRONG_READ = dict(pgse=dict(directions=[[1.0, 0.0, 0.0]], delta=4e-4, Delta=5.5e-4, gradient_strengths=[11.88],
                             slew_rate=1e5))


#: the substrate spec's id in the packs here (the geometry, pools and walls are the walk's own)
PUBLIC_ID = "analytic/myelinated-cylinder-cell"


def public_label(walk):
    """``walk`` with its substrate spec's id :data:`PUBLIC_ID` and no constructor name in the spec's provenance."""
    import dataclasses
    spec = walk.spec
    prov = {k: v for k, v in (spec.provenance or {}).items() if k != "constructor"}
    return dataclasses.replace(walk, spec=dataclasses.replace(spec, id=PUBLIC_ID, provenance=prov))


def _same_but_substrate(a, b):
    """Two builds of one walk, relabelled and not: the same tensors byte for byte, headers differing in substrate alone."""
    assert sorted(a.arrays) == sorted(b.arrays)
    for k in a.arrays:
        x, y = np.asarray(a.arrays[k]), np.asarray(b.arrays[k])
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), k
    assert [k for k in set(a.meta) | set(b.meta) if a.meta.get(k) != b.meta.get(k)] == ["substrate"]


def _writer_maker(writer):
    spec = importlib.util.spec_from_file_location("writer_make_fixtures", writer / "tests/data/host_dither/make_fixtures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_reader_packs(writer, tmp):
    """The writer's reader packs, by its own maker's ``build`` (``build_replay_pack(out_path=)``)."""
    from dmipy_sim.coefficient_walk import CoefficientWalk
    wm = _writer_maker(writer)
    assert tuple(wm.READER_PACKS) == WRITER_PACKS, wm.READER_PACKS
    for name, (w, b, dither, link) in (wm.READER_PACKS | EXTRA_PACKS).items():
        walk = CoefficientWalk.load(str(writer / "tests/data/host_dither" / f"{w}.safetensors"))
        built = wm.build(public_label(walk), b, host_dither=dither, link_field=link, out_path=str(tmp / f"{name}.rpk"))
        _same_but_substrate(built, wm.build(walk, b, host_dither=dither, link_field=link))
        copyfile(tmp / f"{name}.rpk", HERE / f"{name}.rpk")


def build_t3(writer, tmp):
    """The 4,096-walker walk and its dithered, linked pack; returns the walk."""
    from dmipy_sim.replay.bank import build_replay_pack
    from tests._envelope import walk_envelope
    from tests.replay.test_weighted_field import run_walk
    walk, _ = run_walk(n=T3["n"], seed=T3["seed"])
    env = walk_envelope(of=walk.spec, chi_max=T3["chi_max"])
    build_replay_pack(public_label(walk), id="host-dither-t3", license="CC0-1.0", citation="test fixture", envelope=env,
                      field_container=T3["field_container"], position_container=T3["position_container"],
                      host_dither=True, link_field=True, out_path=str(tmp / "t3_cell.rpk"))
    copyfile(tmp / "t3_cell.rpk", HERE / "t3_cell.rpk")
    return walk


def build_strong(writer, tmp):
    """The strong-gradient position pack (:data:`STRONG`), its float positions and its read; the run_walk settings of the
    writer's test walk with :data:`STRONG`'s window and bands, the pack by ``build_replay_pack``."""
    from dmipy_sim.engine.core import _walk_geometry
    from dmipy_sim.fields.hollow_cylinder import HollowCylinderField
    from dmipy_sim.replay.bank import build_replay_pack
    from dmipy_sim.replay.compression import certificate_settings
    from tests._envelope import walk_envelope
    from tests.replay.test_weighted_field import D, H, K, cell
    st = STRONG
    geometry = cell()
    env = walk_envelope(of=geometry.spec, G_max=st["G_max"], chi_max=st["chi_max"],
                        band_hz=st["K"] / (2 * st["window_T"]))
    settings = dict(field_basis=HollowCylinderField.of(geometry, read="exact"), K_c3=K, field_read_interval=H,
                    K=st["K"], envelope=certificate_settings(env), f_band=float(env.band_hz), window_T=st["window_T"],
                    seed=st["seed"], require_gpu=False, block_order=0, events_capacity=24, raw_subset=40)
    walk = public_label(_walk_geometry(st["n"], D, geometry, 2 * st["window_T"], H, **settings))
    build_replay_pack(walk, id="host-dither-pos-strong", license="CC0-1.0", citation="test fixture", envelope=env,
                      field_container=st["field_container"], position_container=st["position_container"],
                      host_dither=True, link_field=True, out_path=str(tmp / "pos_strong.rpk"))
    copyfile(tmp / "pos_strong.rpk", HERE / "pos_strong.rpk")
    pos = np.asarray(walk.position_coeffs)
    assert pos.dtype == np.float32
    np.savez_compressed(HERE / "pos_strong_float.npz", pos=pos)
    (HERE / "pos_strong_read.json").write_text(json.dumps(STRONG_READ, indent=1, sort_keys=True) + "\n")


def strong(writer):
    writer = Path(writer).resolve()
    sys.path.insert(0, str(writer))
    commit = subprocess.check_output(["git", "-C", str(writer), "rev-parse", "HEAD"]).decode().strip()
    with tempfile.TemporaryDirectory() as tmp:
        build_strong(writer, Path(tmp))
    assert _raw_pack(HERE / "pos_strong.rpk")[1]["provenance"]["code"]["commit"] == commit
    new = ["pos_strong.rpk", "pos_strong_float.npz", "pos_strong_read.json"]
    keep = [ln for ln in (HERE / "SHA256SUMS").read_text().splitlines() if ln.split("  ", 1)[1] not in new]
    sums = keep + [f"{sha256((HERE / f).read_bytes()).hexdigest()}  {f}" for f in new]
    (HERE / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"writer {commit}\n" + "\n".join(sums[-3:]))


def window_arrays(arrays, w):
    """Window ``w``'s tensors under the channel names: window 0's unprefixed, a later one's ``s{w}/`` beside the shared."""
    if w == 0:
        return {k: v for k, v in arrays.items() if "/" not in k}
    p = f"s{w}/"
    own = {k[len(p):]: v for k, v in arrays.items() if k.startswith(p)}
    return dict({k: v for k, v in arrays.items() if "/" not in k and k not in own}, **own)


def references(writer, walk_t3):
    import dmipy_replay as dr
    from dmipy_analytic.constants import GAMMA
    from dmipy_replay.replay import compression as rc
    from dmipy_sim.coefficient_walk import CoefficientWalk
    from dmipy_sim.replay import host_dither as hd
    from dmipy_sim.replay.bank import FIELD_DIRECTIONS, stored_field_weights

    out = dict(field_directions=np.asarray(FIELD_DIRECTIONS, np.float64))
    for name in READER_PACKS:
        arrays, meta = _raw_pack(HERE / f"{name}.rpk")
        pm = meta["compression"]["channels"]["susc_field_basis"]
        for w in range(int(meta["walk_params"]["windows"]["n"])):
            arr = window_arrays(arrays, w)
            C, names = hd.decode_field(arr, pm, window=w)
            assert len(names) == 12, (name, names)
            out[f"{name}_w{w}_field"] = np.asarray(C, np.float64)
            out[f"{name}_w{w}_pos"] = np.asarray(hd.read_positions(arr, meta, window=w), np.float64)
    walks = {"cell_walk": CoefficientWalk.load(str(writer / "tests/data/host_dither/cell_walk.safetensors")),
             "lumen_walk": CoefficientWalk.load(str(writer / "tests/data/host_dither/lumen_walk.safetensors")),
             "t3_walk": walk_t3}
    for wname, walk in walks.items():                         # as the walk holds them (float32)
        assert np.asarray(walk.field_coeffs).dtype == np.float32 and np.asarray(walk.position_coeffs).dtype == np.float32
        out[f"{wname}_field"] = np.transpose(np.asarray(walk.field_coeffs), (0, 1, 3, 2))   # (n, win, 12, K)
        out[f"{wname}_pos"] = np.asarray(walk.position_coeffs)                               # (n, win, K+2, 3)
    # the writer's correction at the T3 read, window 0 (the read ends within it)
    arrays, meta = _raw_pack(HERE / "t3_cell.rpk")
    pm = meta["compression"]["channels"]["susc_field_basis"]
    r = T3_READ
    seq = dr.pgse(r["pgse"]["directions"], r["pgse"]["delta"], r["pgse"]["Delta"], bvalues=r["pgse"]["bvalues"])
    gate = np.asarray(seq.effective_gate if seq.gate is None else seq.gate, np.float64).reshape(-1)[:-1]
    T_w = float(meta["walk_params"]["windows"]["T"])
    g = rc.cosine_projection(gate.reshape(1, -1, 1), float(seq.dt), T_w, int(pm["K"]), t0=0.0)[0, :, 0]
    W_eff = stored_field_weights(pm["channels"], B0=r["B0"], chi_iso=r["chi_iso"], chi_aniso=r["chi_aniso"],
                                 linked=pm["linked"], directions=np.asarray([r["b0_dir"]]))[0]
    out["t3_g"], out["t3_W_eff"] = g, W_eff
    out["t3_attenuation"] = hd.field_attenuation(window_arrays(arrays, 0), pm, g, W_eff)
    out["gamma"] = np.float64(GAMMA)
    np.savez_compressed(HERE / "reference.npz", **out)
    (HERE / "t3_read.json").write_text(json.dumps(T3_READ, indent=1, sort_keys=True) + "\n")


def _raw_pack(path):
    """``(arrays, meta)`` of a ``.rpk`` file as stored (safetensors and its ``rpk`` header), no reader's view."""
    import struct
    from safetensors.numpy import load_file
    b = path.read_bytes()
    header = json.loads(b[8:8 + struct.unpack("<Q", b[:8])[0]])
    meta = json.loads(header["__metadata__"]["rpk"])
    return dict(load_file(str(path))), meta


def make_golden(reader):
    """Record the plain pack's decodes and signals using the supplied main reader."""
    reader = Path(reader).resolve()
    git = ["git", "-C", str(reader)]
    if subprocess.check_output([*git, "status", "--porcelain", "--", "dmipy_replay"]):
        raise ValueError("the reference reader's source must be clean")
    sys.path.insert(0, str(reader))
    import dmipy_replay as dr
    from dmipy_replay.replay.compression import read_position_coeffs
    from dmipy_replay.replay.field import susc_path_coeffs

    if Path(dr.__file__).resolve().parent != reader / "dmipy_replay":
        raise ValueError("the reference reader was not imported from the supplied checkout")
    out = {"reader_commit": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()}
    pack = dr.read_rpk(str(HERE / "cell_plain.rpk"), allow_uncertified=True)
    pm = pack.meta["compression"]["channels"]["susc_field_basis"]
    for w in range(pack.n_windows):
        arrays = pack.window(w).arrays
        decoded = {
            "positions": read_position_coeffs(arrays),
            "field": susc_path_coeffs(arrays, pm)[0],
            "position_steps": arrays["pos_band_scale"],
            "field_steps": arrays["susc_path_scale"],
        }
        for name, array in decoded.items():
            out[f"w{w}_{name}"] = {"dtype": array.dtype.str, "values": array.tolist()}

    gradient = dr.pgse([[1, 0, 0], [0, 1, 0]], 8e-5, 1.2e-4, gradient_strengths=[0.29, 0.29], slew_rate=1e5)
    field = dr.pgse([[1, 0, 0]], 5e-5, 2e-4, bvalues=[0.0])
    out["gradient_signal"] = pack.replay(gradient, complex_signal=True, tol=None)
    out["field_signal"] = pack.replay(field, tissue=dr.Tissue(chi_iso=7e-7, chi_aniso=-3e-7), scanner=7.0,
                                      complex_signal=True, tol=None)
    for name in ("gradient_signal", "field_signal"):
        signal = np.asarray(out[name])
        out[name] = np.stack((signal.real, signal.imag), axis=-1).tolist()

    name = "plain_golden.json"
    lines = [f" {json.dumps(key)}: {json.dumps(value, allow_nan=False)}" for key, value in out.items()]
    path = HERE / name
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    sums = HERE / "SHA256SUMS"
    entries = [line for line in sums.read_text().splitlines() if line.split("  ", 1)[1] != name]
    entries.append(f"{sha256(path.read_bytes()).hexdigest()}  {name}")
    sums.write_text("\n".join(entries) + "\n")


def main(writer):
    writer = Path(writer).resolve()
    sys.path.insert(0, str(writer))
    commit = subprocess.check_output(["git", "-C", str(writer), "rev-parse", "HEAD"]).decode().strip()
    with tempfile.TemporaryDirectory() as tmp:
        build_reader_packs(writer, Path(tmp))
        walk = build_t3(writer, Path(tmp))
    references(writer, walk)
    files = [f"{n}.rpk" for n in READER_PACKS] + ["t3_cell.rpk", "reference.npz", "t3_read.json"]
    for f in files[:6]:
        stated = _raw_pack(HERE / f)[1]["provenance"]["code"]["commit"]
        assert stated == commit, (f, stated, commit)
    sums = [f"{sha256((HERE / f).read_bytes()).hexdigest()}  {f}" for f in files]
    (HERE / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"writer {commit}\n" + "\n".join(sums))


if __name__ == "__main__":
    if sys.argv[1] == "golden":
        make_golden(sys.argv[2])
    elif sys.argv[1] == "strong":
        strong(sys.argv[2])
    else:
        main(sys.argv[1])
