# dmipy-replay

The reader of Monte-Carlo diffusion-MRI replay packs: **no walk, no GPU, numpy at its core.**

A *replay pack* (`.rpk`, [replay-pack-spec](https://github.com/dmrai-lab/replay-pack-spec) RPK.md) stores what a
Monte-Carlo walk leaves of every walker that no acquisition changes: its path as sine bands, the pool it is in, its
wall contact and the susceptibility field it read along the way. Every acquisition is then an inner product against
the pack, including any gradient waveform, RF schedule and B1 scale, T2/T1 per pool, surface relaxivity, field
strength and orientation. Packs live on the Hugging Face Hub under
[SubstrateCommons](https://huggingface.co/SubstrateCommons). This package reads them: the Hub client, the pack
container, the acquisition object and its readers (Pulseq, b-tables), the replay, the pose replay over orientation
distributions, the replay phantoms, and the layouts a whole grid of voxels is stored in.

Replace `owner/repo/path.rpk` with the Hub path of your replay pack. Plain replay
serves water that can reach a leaking wall when every drawable permeability for
that wall matches the file. A ladder, a different single walked value, or
unavailable rung tables raises `read_needs_permeability`. A selection confined to
sealed water can still be read plainly.

```python
import dmipy_replay as dr

pack = dr.ReplayPack.load("hf://owner/repo/path.rpk")
seq = dr.pgse([[1, 0, 0], [0, 0, 1]], 0.01, 0.03, bvalues=[3e9, 3e9])        # SI: s, s/m^2
signal = pack.replay(seq)                                                    # the bare diffusion signal
signal = pack.replay(seq, tissue=pack.nominal, scanner=pack.nominal_field_T) # the substrate's nominal tissue
```

The result reports the estimator in `signal.estimator` and the walker-level standard error in `signal.se`.
Replay uses the pack's declared symmetry for a row where that keeps the read's expectation, and the plain mean where it
does not: a pack whose spin weights vary within a pool, a boolean walker mask, an unbalanced encoding, or a field that
varies over the compartment is read as the plain (weighted) mean. Whether an encoding row is collinear is judged at the
precision of the stored waveform (float32), so oblique directions take the sphere's and the cylinder's average. Where the
rows of one sequence need different estimators, `signal.estimator` has one name per measurement and `signal.plan` says
why; a plain mean read for the pack's weights carries the reason in `signal.plan.estimator_note`. Pass
`estimator="naive"` to recover the original scalar read, bit for bit.

A pack you built yourself with dmipy-sim states no certificate, so opt in with `dr.read_rpk("my_pack.rpk", allow_uncertified=True)`.
A published, certified pack needs no opt-in.

`dr.hub.packs("owner/repo")` lists a dataset's packs with their sizes, bands, floors and
licences.

## Reversible binding

Read reversible wall binding from a reflecting walk with banded contact.
See [reversible binding from a free walk](docs/binding.md) for the supported cells and worked example.

## Weighted replay

A pack with a membrane-trial weight column can replay an acquisition at a target permeability in m/s.
Use `pack.replay_weighted(seq, tissue=dr.Tissue(kappa_target=target), v_budget=8.0, weights_tol=0.25)`
to read the weighted signal and its plans. A read of a certified columnar object is served only where (a) its
predicted variance factor `v_raw` is at most its certificate's line `n_v × sd_limit²`, (b) its k-hat is below its
threshold and (c) its floor is at most the certificate's `sd_limit` (`certificate.json` `figures.sd_limit`);
`floor_max=` may tighten (c). A read composed with `voxel_plans` passes the layout's `certificate_limit`. On a
certified `.rpk` pack (whose header states no limit) or an uncertified pack, `2 × v_raw` is held to `v_budget`
(at most 10), and `floor_max=` is the only limit on the floor. The target can be a scalar,
a value per membrane object, or a table indexed by band and object. `pack.replay_weighted_voxels` groups walkers by their starting
voxels. A columnar pack opens its own weight column and returns a weighted result for each requested voxel.
More than 500,000 walkers in one call are refused with their count (`max_walkers=` moves the line): read a large pack voxel by voxel.
With a susceptibility the call reads the field modes its plan needs, or the number in `modes=`, and `read_plan` states both.
One voxel at a wall permeability of 1e-6 m/s, from a columnar pack that carries the weight column:

```python
import dmipy_replay as dr
pack = dr.ReplayPack.open("my-pack/columnar")
seq = dr.pgse([[1, 0, 0]], 0.009, 0.020, bvalues=7.5e9, slew_rate=229)
result = pack.replay_weighted(seq, tissue=dr.Tissue(kappa_target=1e-6), voxels=(2, 7, 0), v_budget=8, weights_tol=0.25, K=pack.bands_for(seq)[0])
print(result.signal[0, 0])
```

`signal` is the magnitude. `WeightedVoxels.plans[v][m]` holds the real and imaginary plans for measurement `m`
in voxel `v`, including each part's standard error. Use `complex_signal=True` to return the complex signal.
When `voxels=` is omitted, the call reads all indexed voxels. Voxels come back in the order asked, all of them in index order, and `voxels` of the result names them.
A path-only view can use its parent pack's weighted replay with the same voxel selection.

For direct access to stored weight blocks, including FINISH weights in source walker order, use
`dmipy_replay.replay.weights.columnar.open_weights`. The stored trial record and its interpretation
are described in the Replay Pack Specification.

Pack readers require a certified per-voxel floor and grid. Pass `allow_uncertified=True` to
`read_rpk`, `ReplayPack.load`, `ReplayPack.open`, or `open_columnar` to read a pack without them.
Its plans and views carry the advisory `"uncertified pack"`. Columnar planning on a layout without
a floor requires the caller to supply `floor=`.

## The g-ratio menu

`pack.replay_g_menu_voxels(...)` reads all walkers in a voxel as one water signal. The result gives the signal
and its standard error per echo, names the water as `extra-axonal`, and lists the pack's starting pool IDs in
`start_pools`. The limits were measured with impermeable walls and starts outside. The menu refuses exchanging
water (`g_limits_unmeasured`), a partial start of exchanging water (`g_partial_exchange_start`), and starts
inside impermeable walls (`g_pool_not_decoded`). A pack whose walkers carry a permeability
reference is refused (`g_read_needs_permeability`): an unweighted read averages over it.

With `pools=`, the total combines outside water, decoded sealed lumens and decoded myelin water by their water
shares for a single voxel covering the entire walked cell. A sub-cell total raises `g_pool_total_needs_whole_cell`.
A cell with unwalked plain axons raises `g_pool_composition_incomplete` because those axons contribute water that
the composition cannot decode.

## The knobs

| knob | how | tier |
|---|---|---|
| any gradient waveform (PGSE, OGSE, PGSTE, b-tensor, arbitrary) | `pack.replay(seq)` | C0 |
| T2 / T1 per pool | `tissue=dr.Tissue(T2={"intra": 0.08, "extra": 0.06})` | C1 |
| surface relaxivity (transverse, longitudinal) | `tissue=dr.Tissue(rho2=, rho1=)` | C2 |
| susceptibility field: B0, chi, its direction | `tissue=dr.Tissue(chi_iso=, chi_aniso=)`, `scanner=7.0` | C3 |
| the substrate's pose | `orientation=` a 3x3 rotation or the lab direction of its axis | all |
| a distribution of poses (Watson, Bingham, an FOD, every pose) | `orientation=dr.Distribution.watson(8.0)`, `dr.FOD.from_sh(c, basis=)`; `pack.pose_response(seq)` | all |
| B1+ scale, finite / shaped pulses, pulse trains, off-resonance | `pack.replay_bloch(seq, b1_scale=0.9, off_resonance_T=)` | all |
| another diffusivity, a smaller or larger substrate | `tissue=dr.Tissue(D=)`, `pack.at_length_scale(s)` | views |
| one pool, every walker | `compartment=1`, `pack.walker_signals(seq)` | |

A pack replays only the tiers it carries and **refuses** a knob outside them by name. It never returns a
plausible number in place of one it cannot compute. Each pack states the envelope it is certified over,
`pack.envelope` (a `dr.Envelope`, in physical terms: the temporal band `band_hz`, the per-axis amplitude `G_max`, the
field strengths, susceptibility scale, refocusing depth and surface relaxivity; `dr.envelope_of("prisma")` is a
scanner class's). A waveform that needs more band than `band_hz` (`pack.waveform_band(seq)`, at the pack's stated
numerical cap less its other certified terms, `pack.truncation_budget`) or plays more than `G_max` on an axis is
refused by name, and so is a field strength or susceptibility beyond the certified field scale (`pack.field_envelope`)
or a relaxivity beyond the contact envelope.

For straight fibres with a recorded independent Gaussian axial step, use
`dmipy_replay.replay.orbit.axial_diffusion(pack, seq)` to obtain the complex
signal and its per-measurement standard error. The read conditions on each
walker's C1 compartment history and sums the axial attenuation on the physics
step grid. An active hollow-cylinder susceptibility field is supported because
its phase follows the transverse path. Use `pack.walker_signals(seq,
axial_diffusion=True)` to get the individual factors.

## Plan before read

A replay reads every stored position band and field mode unless you state `tol=`. It then chooses the fewest whose estimated
truncation error meets the planning target of `tol` (`PLAN_TOL`, 0.25, is the usual one) times the pack's Monte-Carlo floor. Before decoding any band, `pack.plan(seq)`
reports the counts, the error estimate, the variance sources and the bytes to read. A replay result carries that plan
as `S.plan`. Pass `K=` or `modes=` to read a stated depth. For comparisons with exact solutions, read with the default
(`tol=None`) and no explicit count limits: every stored band and mode.

**A weak gradient, or a diffusivity estimate, needs the full read, which is the default; pass `tol=` only to save bytes on a strong gradient.** The planning target is a fraction of the
pack's Monte-Carlo floor and does not know how precise your read is. With a weak gradient the walkers' signals hardly
differ, so the read can be more precise than the target. Leaving bands out removes motion, so the signal then comes
out slightly too high, always in the same direction. On a pack of 122,880 walkers at b = 0.04 ms/µm² it was 0.0001 to
0.0007 too high, which makes a diffusivity taken from it about 0.3 to 1.1 % too low.

A prefix read is bit for bit the full decode cut at
the same depth, and each tensor selection is decoded once per pack and held
(`pack.decode_budget`, `pack.release_decoded()`): up to 1 GiB, and more while as much memory as all packs hold together stays free. A walk
that does not fit is unpacked at every call, and the pack says so once.

**See the answer while the walk is still coming.** A file on the Hub is read a few thousand molecules at a time:

```python
pack = dr.ReplayPack.open("hf://SubstrateCommons/canonical-pores/packs/....rpk")
for S in pack.replay_as_it_comes(sequence, tissue=tissue, scanner=3.0, error=0.002):
    print(S.so_far.walkers, S.so_far.bytes_fetched, S.so_far.seconds, S, S.se)
```

Each answer is the signal of all molecules so far with its standard error. It ends when every error is small enough, or with
the walk. Fifty echo times of a cell of 651 axons with a field and a wall, one core, from the Hub: the first answer after
4 s and 4 MB, the last after 10 s and 19 MB. A file read in part is pinned to its commit; only `pack.load()` checks the
digest of the whole.

**Ask for all waveforms in one call.** `Protocol(sequences)` holds sequences of several echo times and goes through the
walk once for all of them, in `replay` and in `walker_signals`: fifty echo times of 22,000 molecules with a field and a
wall took 0.9 s. `ScannerSequence.stack(sequences)` puts sequences of one timing together;
twelve waveforms read with a field and a wall took 2.6 s in a loop and 0.27 s as a stack, the same numbers. For many
tissues or fields at one waveform, `pack.walker_primitives(...)` goes through the walk once and
`.signal(tissue, scanner)` is arithmetic on it. A pack asked one at a time says so once. With
`DMIPY_REPLAY_TALLY=1` (or a file's name) each pack's calls, waveforms, seconds and bytes unpacked are written when the
program ends.

`S.cutoff_error` estimates the change from dropping stored bands and modes for each measurement. The planner
uses half the projected phase variance, summing the contributions as independent. It uses stored band variances
where available and free-diffusion bridge variances otherwise. Restricted motion can correlate the retained and
dropped phases. In a transverse PGSE replay of restricted cylinders, the measured change exceeded the estimate by
roughly a tenth. `S.plan.error` is also an estimate and can include a tail beyond storage. A full stored read has
zero `S.cutoff_error` and still carries the pack's other errors and walker sampling uncertainty.

Across CPUs the decode is the same to far below the codec step, but not always to the last bit. Measured over 675
decoded arrays of the test fixtures, across the OpenBLAS core (the host's AVX-512 kernels against the Nehalem and Sandybridge ones),
numpy's CPU dispatch on and off, and 1 or 2 BLAS threads, `log_w` moves by at most 4.4e-16 absolute (2⁻⁵¹; at most
4.5e-12 of the codec step `delta`) and a served value (an image, a weighted signal, a plan's value, floor or terms) by
at most the same 4.4e-16 absolute (numpy 2.4.6 and 2.5.5): about 11 orders of magnitude below the codec step. The causes are numpy's CPU-dispatched
`exp`, `log`, `log1p`, `expm1`, float `**` and complex `abs`, and two OpenBLAS `@` products; summation order is not
one, and the thread count moved nothing. Bit-for-bit equality of a decode (custody) is therefore a property of one
pinned environment, the numpy dispatch targets, the BLAS core and the thread count, which a custody record states.
`tests/test_decode_cross_setting_band.py` holds the decode to this band, with a stated 4x margin, under
`OPENBLAS_CORETYPE=Nehalem` and `=Sandybridge`, numpy's AVX-512 dispatch off, and a forced core with it off. A forced
core is skipped by name where numpy detects no SSE4.2 (Nehalem) or AVX (Sandybridge); `Haswell` is no longer forced, as it crashed (SIGSEGV) on AVX-512 AMD hosts.

Coverage guarantee: a successful whole-band session ran **at least two** distinct band comparisons. A case is skipped only by a named,
host-derived reason: no AVX-512 target for numpy to disable (`decode_band_no_avx512`), no SSE4.2 or AVX for a forced
core (`decode_band_blas_core_unsupported`), or a forced core that is the host's own OpenBLAS default, which would switch
nothing (`decode_band_default_core`; the combined case then takes the other core, or is skipped as `decode_band_no_alternate_core` where none is runnable). A host with AVX and SSE4.2 but no
AVX-512 still runs both forced-core cases. `tests/conftest.py` enforces the contract: when a pytest session selected the
whole band and ran fewer than two comparisons, it exits non-zero with `decode_band_coverage: ...` naming each skip, so
a host that cannot compare fails the run instead of passing with every case skipped. A session that selects only part of
the band (`-k`, a node id) is not held to it.

The local reader decodes CLASS `one_step` position bands in x, y, z order with the existing bitshuffle reader and applies the pack's `pos_step` to each axis.

A pack on the Hub need not be downloaded to be replayed:

```python
pack = dr.ReplayPack.open("hf://owner/repo/path.rpk")
plan = pack.plan(seq)            # header, plus rung tables on packs with permeability weights
S = pack.replay(seq)             # fetches the planned tensors by HTTP range
whole = pack.load()              # the whole file, checked against the dataset's manifest
```

## The Hub

### An address names its commit

```
hf://owner/name/path/to/pack.rpk                    the dataset's main
hf://owner/name@REVISION/path/to/pack.rpk           a commit sha, a tag or a branch
hf://owner/name@feature%2Fx/path/to/pack.rpk        a branch with a slash is percent-encoded, as the Hub client writes it
```

One parser reads the address on every route that takes one: `ReplayPack.open`, `ReplayPack.load` (also with `windows=`),
`read_rpk`, and the Hub client's `fetch`, `fetch_windows`, `fetch_tree`, `manifest` and `packs` (these take
`owner/name[@REVISION]` where they take a dataset and no path); the single-pack, the columnar and the time-segment layouts
alike. `revision=` gives the revision beside an address that states none; beside an address that states another one it is
refused by name (the same one twice is fine), and `revision=` with a local path is refused too, as a local file has none.

The revision is resolved to its full commit sha once, when the pack or layout is opened, and every file of that open is
asked for by the sha, so a branch that moves between two requests cannot mix two commits. The opened pack states what it
was read at, also when a branch or nothing was given:

```python
pack = dr.ReplayPack.open("hf://owner/name@dev/path.rpk")
pack.pinned            # Pinned(repo='owner/name', sha='3f9c...', path='path.rpk')
pack.pinned.uri        # 'hf://owner/name@3f9c...(40 hex digits)/path.rpk': reopens exactly this pack, whenever it is read
```

`pinned` is the same on every route (`None` for a local file). A whole pack is downloaded once into the cache
(`$DMIPY_REPLAY_CACHE`, else `~/.cache/dmipy-replay`) **keyed by the commit sha**, and its sha256 is checked against the
manifest's row at the same commit; a mismatch is refused. A file the Hub states a sha256 for is kept once by that digest, however many revisions carry it, and checked against it on arrival; set `DMIPY_REPLAY_CACHE_MAX_BYTES` to limit the cache, and see it or empty it with `python -m dmipy_replay.replay.hub_cache info` / `clear`. A full sha that is cached needs no network. A pack read by byte
range or by `windows=range(k)` (a pack's leading storage windows) is not downloaded whole.

Three refusals, each naming the address: an unknown revision (`UnknownRevision`), a file the revision does not have
(`NoSuchFile`), and a dataset that is private or does not exist (`PrivateOrMissing`: the Hub answers both the same way,
and the message says so). The last also says where a token is read from (`HF_TOKEN`, then the Hub client's token file)
and whether one was found; it never shows the token. A token is sent only to the Hub's own host, also across a redirect:
a redirect to another host (the Hub's CDN) is followed without it. Public datasets need none.

## Orientation distributions and phantoms

A pack answers for one microstructure at any pose; a voxel holds a distribution of poses. `pack.pose_response(seq)`
expands the pack's response over every pose of its substrate in the real Wigner basis (`dmipy_replay.replay.so3`), by
the closed form (the per-walker Rayleigh expansion) or a quadrature, with its band and a certified misfit; a
`Distribution` (one pose, an axis, a Watson, a Bingham, uniform) or an `FOD` composes against it by an inner product,
which is what `replay(orientation=...)` does. `pack.pose_series(classes)` takes every encoding class of a machine in
one pass over the walkers; `dmipy_replay.replay.pathways.train_response` an RF train as a sum of gates;
`pack.study(Study(...))` a protocol on several tissues and scanners at once.

For collinear encodings, pass `axial_diffusion="free"` to `pack.replay` with
`estimator="axial-orbit"` at one pose or `estimator="odf"` with an `FOD`.
The read averages the transverse phase over the azimuth and replaces the walk's own motion along
the fibre with free diffusion in continuous time at each walker's starting-pool diffusivity,
integrated exactly over the held gradient -- no step law is asked of the header. The pack must
declare straight, infinite cylinders parallel to the open stored z axis, sealed walls (zero
permeability declared, no bound water) and no field term; a permeable, finite, curved or
across-fibre wall, a binding wall, an unstated axis and the bound-pool arguments
`T2_b`/`T1_b`/`delta_omega_b` are refused by name. The result's plan names the choice in
`estimator_note`. Length and diffusivity views read their own changed diffusivity. The `axial`
estimator is unchanged: it sums the walk's own axial motion on its physics step grid and keeps
its declaration demand. See the derivation and the angular tail bound in
[`odf_read`](dmipy_replay/replay/odf_read.py).

A **replay phantom** (`.rph`, RPH.md) is a voxel grid that cites packs: `dmipy_replay.phantom.Phantom.compose(grid,
fractions=, orientation=)` places packs and closed forms (`PackSubstrate`, `FreeWater`, `Inert`) in voxels with a pose
per voxel (`Peaks`, `ODF`, `Watson`, `Frames`, `Fan`), `Phantom.partition(pack, grid)` cuts one walk into the voxels
its walkers started in; `replay(seq, scanner=)`, `replay_train` and `replay_bloch` image it, with a machine's own
field, gradient non-linearity and concomitant fields per voxel (`ScannerLimits`); `write` / `read` the file.

## Layouts of a whole grid

- **The columnar layout** (`dr.ColumnarPack`, `ReplayPack.open("hf://owner/name/prefix")`): the walkers of a grid of
  voxels in columns, read by reference over HTTP range requests. `plan(seq)` and `plan_for_envelope(envelope_of("prisma"))` say
  which bands, field modes, tiers, rows and bytes an acquisition (or every waveform inside an envelope) needs.
  For a layout with permeability weights, planning checks the rung tables. `view(K=, voxels=)` is a
  `ReplayPack` of the selected rows, and `image(seq)` replays the grid in one pass over those rows.
- **The time-segment layout** (`dmipy_replay.replay.time_segments.TimeSegmentLayout`): a walk contracted once
  against the terms of stored partitions of its time (constant segments, trapezoids, cosines, tensor encodings), so
  that every acquisition built on a stored partition, at any amplitude and direction on each term, is a few products
  per walker. `fit(seq)` names the partition a sequence fits and refuses one that fits none; `image(seq, tissue=,
  scanner=, b0_direction=)` forms every voxel's signal and split-half floor from the packed words.

## Acquisitions

Every acquisition is a `ScannerSequence` (replay-pack-spec ACQUISITION.md): the physical gradient, the RF schedule,
the readout. Builders cover the families (`pgse`, `pgste`, `fexi`, `ogse`, `cpmg`, `constant_gradient`, `gre`, `mgre`, `bssfp`, `ste`, `pte`, `dde`, `tde`, `mde`,
`splice`), and
**Pulseq files are read natively**:

```python
from dmipy_replay.sequences.pulseq import from_pulseq
seq = from_pulseq("my_diffusion.seq")           # gradients exactly, every RF pulse with the B1(t) it plays
pack.replay_bloch(seq, b1_scale=0.92)           # the real pulses at 92 % transmit
```

The reader is the file's own text and numpy (formats 1.4 and 1.5). Each RF pulse carries its played B1(t) as its
envelope, including shape, phase and carrier offset, so the vector-Bloch route plays the actual pulse. A B1+ *map*
is not part of a Pulseq file; it is the `b1_scale` knob (per pack, or per walker).
For a varying-phase pulse without a stated flip, `flip_deg` is the Bloch rotation from equilibrium at its carrier,
so a multiband pulse can have a near-zero centre flip while exciting its bands.

A b-value table (s/mm², one direction per volume) is `from_btable(bvals, bvecs, delta=, Delta=, TE=)`. A table
carries no timing, so `delta` and `Delta` are required; nothing fills them in from a default.

For T1 mapping, build one recovery delay per acquisition with `inversion_recovery` or `saturation_recovery`.
Both use an unweighted GRE readout. Times are in seconds, and the recovery delay runs from the end of the
preparation RF to the GRE excitation. For saturation, the delay includes the explicitly declared crusher.

```python
from dmipy_replay import B1Pulse, inversion_recovery, saturation_recovery

pulse = B1Pulse.adiabatic_hs(0.008, 1e-5, peak_b1=22e-6)
ir = inversion_recovery(0.5, TE=0.003, dt=1e-4, pulse=pulse)
sr = saturation_recovery(0.5, TE=0.003, dt=1e-4, crusher_duration=0.004, crusher_cycles=2)
```

IR defaults to an ideal instantaneous 180° and SR to an ideal instantaneous 90° followed by the crusher.

`vfa_spgr` builds an ordered protocol of independent unweighted GRE trains, one per flip angle. Each
train plays the specified dummy excitations at TR intervals and reads the final excitation at TE.
The crusher follows the nominal echo time of every dummy repetition, and every excitation carries
RF-spoiling phase: `phi_n = phi_(n-1) + n * Phi`, `phi_0 = 0`, with `Phi = rf_phase_increment_deg`
(117° by default; Zur et al., Magn Reson Med 1991;21:251), stored as each event's `axis_deg`. With
`rf_phase_increment_deg=0` the train is spoiled by the crusher alone, which leaves transverse coherence that
later pulses rephase.

```python
from dmipy_replay import vfa_spgr

vfa = vfa_spgr([5, 12, 20], TR=0.015, TE=0.003, dt=1e-4, n_dummy=500,
               crusher_duration=0.004, crusher_cycles=4)
```

The closed form for complete spoiling is `sin(alpha) * (1 - E1) / (1 - E1*cos(alpha))`, with
`E1 = exp(-TR/T1)`; it peaks at the Ernst angle, `arccos(E1)`. It assumes the transverse magnetisation is
gone before every pulse. RF spoiling approximates that and is not exact. Against the closed form (TR 12 ms,
TE 3 ms, T2 90 ms, T1 800 ms, 500 dummies, static ensemble of the emitted train) the residual is +0.4 % at 5°,
+0.05 % at 10°, −2.5 % at 20° and +12 % at 40°; it grows with flip angle and with T2 long against TR. The
crusher alone gives −16 % at 5° and +187 % at 40°. Choose the dummy count for convergence at the expected T1
and flip angles, and use B1+ calibration for the effective flip angles in a T1 fit.

The reader's vector-Bloch replay recovers the longitudinal part toward 1: between and during
pulses, each walker's `Mz` follows `Mz(t+dt) = 1 + (Mz(t) - 1) exp(-dt/T1)`; the equilibrium is 1 per
walker for every pool, since a pool's water weight is counted once, in the spin weights. A walker starts at
`M = (0, 0, 1)`, relaxes with the rate of the pool it is in, and the regrown part carries no phase from
before -- it is the same for every walker of a pool. These inversion, saturation, and VFA schedules
with a recovery interval are served with their T1-dependent values; with no finite T1 stated the
numbers are bit for bit the previous ones.

Look-Locker would still need a timed train of low-flip-angle readouts after one inversion and a correction
from apparent T1 to T1; the longitudinal regrowth between readouts it also calls for is what the route now
applies.

## Dependencies and licence

`numpy`, nothing else, for everything above but the pose expansion: `import dmipy_replay` loads numpy alone
(`tests/test_light.py`). The `.rpk` and `.rph` containers are read and written without the safetensors wheel
(`dmipy_replay.replay.container`, the file mapped copy-on-write) and the Hub over plain HTTPS with the standard library.
The extras: `pose` (scipy, threadpoolctl: the pose expansion's special functions and rotations, and the CPU thread
cap, `dr.cap_cpu_threads` / `DMIPY_REPLAY_CPU_THREADS`), `jax` and `torch` (the same arithmetic on another array
library and device), `all`. `DMIPY_REPLAY_CPU_THREADS`, like an argument to `dr.cap_cpu_threads`, states the cap
outright, up or down; with neither, the cap only lowers — each BLAS pool and torch keeps the smaller of the default
(8, bounded by the usable cores) and the threads it already has, so `OMP_NUM_THREADS=1` stays at one. Every route runs
on numpy unless `backend="jax"` or `backend="torch"` is stated; a route
whose extra is not installed is refused with its `pip install 'dmipy-replay[...]'`.

The **code** is Apache-2.0. The **packs** have terms of their own: the walks of SubstrateCommons are free for research and
teaching (CC BY-NC-SA 4.0), and use in a product or a paid service needs a licence. `pack.license` gives the terms of the
walk, `pack.source_license` the licence of the shape that was walked, where the header names one. A header that does not
state the walk's terms says so in `pack.license`: they are in its dataset.

When a pack is opened, one line on the log says the terms of its header, once a session for each dataset. It blocks nothing. The
environment variable `DMIPY_REPLAY_TERMS=quiet` leaves it out.

## How this relates to dmipy-sim

[dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) walks the substrates and writes the packs and layouts: the walk,
the encoding, the certificate, publishing, and the operations that re-encode a pack (`truncate_pack`, `rewindow_pack`,
`prefix_pack`, `extend_pack`). It imports this package for everything a reader does and re-exports none of it, so
there is one `ReplayPack` and one implementation of every reading. `tests/test_parity.py`, `tests/test_columnar.py`
and `tests/test_time_segments.py` hold this package's reads to dmipy-sim's own reads of the same packs and layouts
(records taken at dmipy-sim `8d7b97f`, frozen). The reference in `tests/parity/` checks bitwise agreement across the two packages.
