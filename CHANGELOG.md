# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

- Columnar field views now preserve declared exact weighted-field values across walker, voxel and byte-range
  selections, using the same decoder as replay packs.
- The g-ratio menu now enforces its measured limits for impermeable walls and starts outside.
  Exchanging water, partial starts of exchanging water, and starts inside walls require a direct read.
  A pack with a permeability reference is refused. The menu reports the water and starting pools for
  each allowed read.
- With `pools=`, a g-ratio total requires one voxel covering the whole walked cell, where the stored
  water shares apply. A total with unwalked plain axons is refused because the decoder lacks their
  signal. The outside-water read is available without `pools=`.
- A read that omits required sealed-lumen or myelin water now raises `tissue_water_missing`. The
  message directs the reader to the reuse route and gives the omitted share when the header states
  the water areas.

### Free water in a voxel, and echoes inside a pulse

- **Free water in an analytic voxel gave wrong values in `ReplayPhantom.replay_bloch`, in every release up to 0.3.5.**
  Its relaxation was counted as T2 over the whole echo time, and the voxel's field was put on after the last pulse.
  The voxel now takes the pulses, the field and both relaxation times together, as a packed substrate does. Examples
  (T1 1 s, T2 50 ms):

  | Sequence | 0.3.5 | Now |
  | --- | ---: | ---: |
  | Stimulated echo, short 90° pulses at 0, 5 and 25 ms, read at 30 ms, no field | −0.538 | −0.784 |
  | Spin echo, 3 ms pulses starting at 0 and 10 ms, read at 21.5 ms, no field | 0.651 | 0.671 − 0.002i |
  | The same with a field of 50 Hz | 0.651 | 0.507 − 0.036i |
  | Gradient echo, one 30° pulse of 2 ms, read at 12 ms, field of 50 Hz | 0.393 | −0.375 − 0.124i |

  A spin echo with short pulses was right and stays the same to 0.004. `ReplayPhantom.replay`, which plays no pulses,
  is not touched.
- **A signal read inside a pulse with a carrier offset is now stated in the scanner's frame.** It was stated in the
  turning frame of the pulse. Two 60° pulses at 500 and 1,000 Hz with an echo inside the second gave 0.10 − 0.64i in
  0.3.5 where −0.26 + 0.61i is right. Echoes after the pulses keep their values.
- **A sequence that ends inside a pulse plays only what fits.** The rest of the pulse was pressed into the last instant.
  The state is now the one a longer sequence has at that time. A pulse that begins after the end is refused.

### RF flip calibration

- `B1Pulse.windowed_sinc` now scales the signed area of the envelope. Negative side lobes undo part of
  the rotation. In 0.3.x these default-Hamming pulses (1 ms, 1 µs raster) tipped less than requested.

  | Requested flip (°) | Zero crossings per side | 0.3.x rotation (°) | 0.3.x abs(Mxy) | 0.3.x Mz | Corrected rotation (°) |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 90 | 2 | 79.1 | 0.982 | 0.189 | 90 |
  | 90 | 3 | 68.9 | 0.933 | 0.360 | 90 |
  | 180 | 2 | 158.3 | 0.370 | −0.929 | 180 |
  | 180 | 3 | 137.8 | 0.672 | −0.741 | 180 |
  | 700 | 3 | 536.0 | 0.071 | −0.997 | 700 |

  Remove any manual increase to the constructor's requested flip and pass the desired rotation directly.
  The higher peak B1 needed to play that rotation can affect scanner limits. For existing sampled
  waveforms, keep the samples to retain the played pulse and update any declared flip to its signed area.
  Phase-varying pulses require a declared design flip, so `B1Pulse.composite([(90, 0), (180, 90), (90, 0)], ...)`
  now needs `flip_deg=180`; in 0.3.x it was accepted without one. `total_nutation_rad` and `total_nutation_deg`
  report the integral of the nutation rate.

### Echo readouts

- A refocusing schedule can specify which echoes it reads. With one stated readout, replay and planning
  use that echo's diffusion encoding, relaxation and field history. Echo times include only rephasings
  reached before the next pulse. Multiple stated readouts can be read with vector Bloch replay.

### Echo time with preparation

- Builders measure TE from the centre of excitation. Set `t_prep` to at least half the excitation
  duration to play a finite excitation. The encoding and readout move with the RF schedule. The walk
  must cover the full grid, including preparation. The default preparation time is zero.

### Breaking

- With a nonzero preparation time, FEXI reports TE and transverse time without the preparation.
  Its RF pulses, gradient blocks, mixing time and readout keep their previous placement. Scalar relaxation
  excludes the idle time before excitation from T1 attenuation.

- **A finite pulse that begins before the sequence is refused.** A pulse is stated by its centre `t_s` and its length
  `duration_s`, so one centred earlier than half its length (for example a 2 ms excitation centred at `t = 0`) begins
  before `t = 0`. `replay_bloch` pressed its first half into `t = 0` and ended it at half its length, where
  dmipy-sim's forward engine started it at the first step and played all of it; the two engines gave different states.
  Both now refuse it by name, `rf_pulse_starts_before_sequence`, and the message states the earliest valid centre,
  `duration_s / 2`. Nothing is shifted or clipped. A hard pulse (`duration_s = 0`) at `t = 0`
  and a pulse that begins exactly at 0 play as before, and the replay of a window (`t0` given) is unchanged. Move the
  pulse's centre to half its length to keep it; the values of the pulse it replaces differ, because the reader had
  cut its first half.
- `pack.study(study)` now uses the same estimator as `pack.replay` for each measurement. Values can change when a pack
  declares a symmetry that allows averaging. Pass `estimator="naive"` to request the direct walker mean. The study
  result's `.se` gives the standard error for each tissue, scanner and measurement.
  A study of many settings takes longer: 24 tissues on 50,000 walkers and 64 directions take about three times as long as before;
  that figure is one workload's benchmark, not a promise.
  Even with `estimator="naive"` the delegation changes what a study reads: the field's direction and scale, the
  field-band selection, the tissue's time views and replay's eligibility checks all follow replay now (0.3.5's study
  used the default-axis field projections -- on the checked magnetic pack with B0 along x, 0.67326185 becomes
  0.67244300, SE 0.00449557), and a diffusivity view is formed and served where 0.3.5's study refused until the view
  was contracted by hand (D = 1.6e-9 on a walk at 2e-9). Three qualifications: agreement with a replay of the FULL
  acquisition does not guarantee agreement of a solo row under a shared cutoff (the batch and the solo read can
  choose different band counts); the bound-pool restriction remains -- `study` refuses a relaxing bound-pool read
  and offers no bound-pool inputs; and `.se` can be NaN on routes where replay has no standard error. The read now
  repeats per acquisition and per pair.

- **The default replay is a different estimator.** A plain `pack.replay(waveform)` may now return a different, less noisy
  value than in the last release. It uses the pack's declared symmetry where that keeps the expectation of the read, and
  the plain (weighted) mean where it does not. `result.estimator` names the estimator that ran: one name, or, where the
  rows of one sequence were read by different ones, a tuple with one name per measurement in acquisition order (the rows
  that allow an average take it, the others are read by the fallback, the plain mean or, for an orientation distribution, the
  pose expansion, each with its own `.se`, `.cutoff_error` and plan;
  a `Protocol` keeps one entry per sequence). `result.se` is one standard error from that read's walkers. The orbit
  averages (axial, full, ODF) are used only where
  - the encoding of a row is collinear at the waveform's own precision (a float32 waveform is judged at a relative
    residual of `4 eps sqrt(n_t)` of its largest sample, not at a fixed 1e-12, which no oblique float32 row met);
  - the pack's spin weights are constant within every selected pool: weights that vary within a pool (a position-dependent
    weight, as a recertified merge writes) are not invariant under the symmetry, the average would estimate another
    quantity, and the read is the plain weighted mean, with `result.plan.estimator_note` saying why;
  - the selection is a pool by id (a boolean walker mask is never averaged), the field term is off or uniform over the
    compartment, and the encoding is balanced.

  Pass `estimator="naive"` to get the previous result for the same waveform and read settings, bit for bit (checked on ten
  cases: relaxation over two windows, relaxivity, a pose, `tol=None`, and others). An explicit estimator that the read does
  not allow is refused by name (`axial-orbit: ...`, `full-orbit: ...`, `odf: ...`, `... needs the pose expansion`,
  `unknown replay estimator`), and so is a `ScannerSequence.select` row outside `range(n_meas)`.

  Two qualifications to this summary. On an eligible pack that declares straight fibres, the automatic estimator can
  select a conditional Gaussian axial-diffusion read whose value, standard error and transverse-only plan differ from
  the ordinary walk estimate, and an explicit `axial` can be refused with `axial_diffusion` diagnostics (the geometry,
  increment declaration, physics step, occupancy, gradient or field). And the bit-for-bit promise of
  `estimator="naive"` holds only where the same read remains admitted, with its timing, occupancy clock and input
  waveform unchanged.

  **What a user sees who upgrades the reader alone**, with dmipy-fit 3.1.0 (its pin is `dmipy-replay>=0.3.1,<0.4`):
  dmipy-fit's own values stay bit-identical, since its engine reads the plain mean; `pack.replay()` on a pack with a declared
  symmetry changes within its stated error, by up to 1.0e-2 in the signal on the committed test packs (2.6e-4 to 1.0e-2 on the
  five comparisons fit 3.1.0's tests make against `pack.replay()`, the largest on a pack of two windows, imaginary parts
  included), so fit's engine and `pack.replay()` no longer agree to 1e-7 until `estimator="naive"` is passed;
  `estimator="naive"` returns the 0.3.5 numbers bit for bit (checked on the committed packs; a sequence whose grid
  runs past its echo is the exception -- see Fixed); and fit's phantom models on an oriented `ModelSubstrate` are
  refused (next item) until fit states its angular band, which is a change of its own in dmipy-fit.

  Pairing, plainly: the comparison above with dmipy-fit 3.1.0 is conditional -- fit states `dmipy-replay<0.4`, so
  reading it against this release forces a pairing outside fit's stated dependency, and the released simulator 3.0.2
  states `>=0.3.5,<0.4` as well. The 0.3.5 pairing advice is valid for 0.3.5; it does not by itself establish
  pairing with this release.
- **A closed-form pose response must state its angular band.** `analytic_pose_response` (and so `ReplayPhantom.replay` with
  an oriented model substrate) refuses a form that has no `angular_band(seq) -> (L, eps)`, or one past 256 orders, by name.
  A response sampled at finitely many poses cannot bound its own content between the samples, so a closed form now states
  its band (within `eps` of a spherical polynomial of degree `L` in the substrate axis); the grid is sized to it, the content
  up to `L` is computed, and `eps` is carried into the bound. `FreeWater` states `(0, 0.0)`. A dependant's own forms need the
  method: dmipy-fit's `ModelSubstrate` does not state it yet, and its phantom models are refused until it does (a change in
  dmipy-fit, not in this one). The requirement applies where an analytic projection is needed -- a phantom that evaluates
  the model directly at each point pose needs no band -- and the projection also refuses an invalid band record, an
  unsupported input row-subsetting and a response that exceeds its declaration, by name; it can compute different
  coefficients and bounds than before.

- **`compression.occupancy_at` requires `event_clock_offset`.** Its third argument is followed by the keyword-only
  `event_clock_offset` (s), which has no default: a call without it raises `TypeError`. Released dmipy-sim 3.0.1 calls it
  without (`replay.continuation.end_state`).
- **A window cut from a longer walk states where it opens.** A read that mixes stored event times with the acquisition
  clock places them by `provenance.window`: its `index`, or its `t0` (s), which the prefix packs of released dmipy-sim
  3.0.1 state. A record with neither is refused as `window_opening_missing`.

### Changed

- Replay results show the per-measurement `.cutoff_error` estimate beside `.se`. It uses half the projected
  phase variance of omitted stored bands and modes, assuming independent contributions. A restricted-cylinder replay
  exceeded the estimate by roughly a tenth. Use `tol=None` without explicit count limits for a full stored read
  with zero cutoff error, including when comparing with an exact solution.
- Opening a pack now checks its surface-relaxivity promise. Two packs are refused by name that the last release
  opened: one whose envelope allows a positive relaxivity but whose contact channel is not stored
  (`surface_promise_without_channel`), and one whose `surface_relaxivity` flag contradicts the bound it states
  (`surface_flag_mismatch`). Such a pack never held what a relaxivity read needs, or says two things about it: walk
  it again, or build it with an envelope whose relaxivity bound is zero. In the same way a header that contradicts
  itself or its file is refused: a field flag against the field channel's declaration (`field_flag_mismatch`), or a
  channel declared absent whose tensors are stored (`channel_storage_mismatch`). A check of the header alone, without the
  tensor names, judges only what the header declares.

- The Miller recurrence for the spherical Bessel functions is written once (`so3.miller_step`, `so3.miller_normalise`,
  generic over the array namespace); the host, JAX and torch kernels call it.

- The decode-band test no longer forces `OPENBLAS_CORETYPE=Haswell`, which crashed (SIGSEGV) on AVX-512 AMD hosts. It forces
  `Nehalem` and `Sandybridge` instead (kernel paths other than the host's, within the same stated band), each refused by
  name where numpy detects no SSE4.2 / AVX, so a successful whole-band session ran at least two comparisons. A session that selects the whole decode
  band and runs fewer than two comparisons now exits non-zero (it used to pass with every case skipped), and a forced core
  equal to the host's own OpenBLAS default is skipped by name (so is the combined case where no other core is runnable); a setting run twice counts once. Test-only; the decode is unchanged.
- `from_pgste_waveform` returns a sequence of family `'waveform'`, not `'pgste'`. It accepts any designed gradient
  waveform, so labelling it `'pgste'` made a consumer that routes by family (a PGSE closed form for `pgse`/`pgste`)
  treat it as a canonical PGSTE. Only `pgste(...)` carries `'pgste'`. The stimulated-echo structure is unchanged
  (`stimulated_echo`, `TM`, `encoding.ste_flip_angles`). Nothing in this package reads family `'pgste'`.

- **The Bloch route recovers the longitudinal magnetisation toward 1.** `replay_bloch` (numpy and JAX)
  serves every schedule a finite T1 states, where 0.3.5 decayed `M_z` toward zero: between and during pulses each
  pool's `M_z` follows `M_z(t+dt) = 1 + (M_z(t) - 1) exp(-dt/T1)`: the equilibrium is 1 per walker for every pool, a pool's water
  weight being counted once, in the spin weights, so a tissue at rest stays at rest. A walker starts at
  `M = (0, 0, 1)` and relaxes with the rate of the pool it is in; the regrown part carries no phase from before and is the same for every walker of a pool. With
  no finite T1 stated the numbers are bit for bit 0.3.5's. The numbers move exactly where a later pulse tips
  regrown magnetisation back into the read: stimulated echoes, inversion and saturation recovery, and
  repeated-excitation trains with a finite T1. One example, a 20-pulse 60-degree train (one pulse every 100 ms,
  T1 1.0 s, T2 80 ms, read at 1.901 s) on static walkers: 0.3.5 reads `-1.979818315260757e-07j` (its decay-only
  model), the recovering route reads `-0.12265408440730785j`.

### Fixed

- **A Hub token is sent only to the Hub's own host.** It went with every request, and urllib copied it into a redirect
  to another host (the Hub's CDN); a redirect to another host, and a CDN location kept from an earlier read, now go
  without it.

- **A lumen read on a rung that ends before the echo bounds its error** (`reuse.read_lumens`). For a view whose
  walk ends before the echo, the phase contribution to `ObjectRead.dropped` is `min(p, 2)` per measurement, with
  `p = gamma (a + |c|) int |G_perp| dt + gamma a |g1| int |gate| dt + gamma int |G_z| sqrt(z2 + 2 D t) dt` over the
  omitted span. The transverse bound uses the lumen radius and the axial rms includes the spread from the start
  of the walk. The bound applies to the read's mean. The omitted-gradient contribution is zero when the gradient
  is off over that span, and the total omitted error is zero when the view covers the echo.
  `read_lumens` completes bulk relaxation (`T2`, `T1`) and wall contact (`rho2`, `rho1`) over the full gate.
  Wall contact adds `2 (1 - exp(-x))` to the bound, where `x` is the mean contact exponent over the missing span.
  This allowance covers correlation between phase and contact. `pool` and `compose_voxel` propagate the bound.
  The reader serves an echo beyond the scaled walk when its omitted-tail bound meets the rung's cap. Above the cap,
  `reuse_rung_too_short` reports the scaled walk duration and the echo time. A sheath with an active gradient or
  field gate beyond its scaled surface window is refused as `surface_window`.
- **An echo beyond the walk is refused by name, on every route that takes one.** `echo_beyond_walk` names the echo
  time and the walk's duration, both printed in full so the two times always differ. It is enforced by `replay`,
  `replay_bloch`, `walker_signals`, `walker_phases`, `field_term_active`, `plan` and `waveform_band`, and so by
  every route that delegates to them (`study` included); until now the scalar per-walker routes served an overlong
  echo, and a 0.3.5 user sees one refused where it was read out to the grid's end. The refusal compares the
  sequence's readout TIME with the walk, not its grid span: a zero tail past the echo neither counts nor demands a
  window the pack does not hold.
- **Nothing after the stated readout counts.** Relaxation, surface contact, gradient phase and field phase all stop
  at the echo: a 5 ms echo on a 7 ms grid with T2 = 31 ms reads exp(-5/31) = 0.8510449577, where 0.3.5 read
  0.7978725137 by relaxing through the 2 ms of dead time. A sequence with several echoes is refused by name
  (`multi_echo_read`) on a route that reads one value per measurement; `replay_bloch` reads each echo at its own
  time. A sequence whose grid ends at its echo is read bit for bit as before.
- **An echo at the walk's end with a pulse at the same instant reads the state after the pulse** (-i for a hard
  90°), as an in-walk echo after a pulse does; it read the state before the pulse.
- **An imported Pulseq file's clock begins at its first pulse, whatever its frequency offset.** A preparation played
  before the excitation -- an inversion at zero offset -- now starts the walk instead of lying outside it, and the
  echo, the grid span and an explicit `readout_s` interval shift with the clock; the b-value can change as well when
  a slice gradient or another nonzero moment remains at the echo (the encoding gate still opens at the excitation
  centre, but that does not keep b fixed). The onset claim holds for native imports without a preserved dmipy grid
  or RF schedule. Signals of imported block pulses were up to 0.7 % too high in the cases checked, and a block
  example with a nonzero remaining moment exceeds that; a walk made to the old imported clock may now fail
  `echo_beyond_walk`.
- A relaxation read of a later window taken on its own (`pack.window(i)` with `i > 0`, or a pack that dmipy-sim cut from a
  longer walk at `t0 > 0`) applied no T1 or T2 to walkers whose pool is stored as events: it returned 1 where, for example,
  0.56 is exact. The whole pack and its first window were read correctly.
- The default axial read's J0 is a table on numpy alone, exact to 1e-14 for arguments up to 10,000; `orbit.axial_orbit` no longer
  needs the `pose` extra. The default read of 100,000 walkers in 64 directions takes about 1.5 times as long as the plain mean.
- A pack that was cut from the middle of a longer walk and then continued is refused when its windows are read
  (`window_clocks_mixed`): the event times of its parts are on two clocks. A pack cut from the start of a walk is not affected.

- The analytic pose projection (`analytic_pose_response`) no longer reports a bound a kernel can exceed: a response
  sampled at finitely many poses cannot bound its own content between the samples, so the declared angular band and its `eps`
  are carried into the bound. (Forms that state no band are refused: see Breaking.)
- Watson zonal ratios keep full accuracy at every concentration: the series (positive weights, a window of
  `14 sqrt(kappa)` terms around its peak, no gamma-function cancellation) is used up to `kappa = 1e10`, where the
  leading asymptote is below `1e-13` for every order to 64; the first-order asymptote that took over at `kappa = 700`
  was off by `4e-3` at order 16. Equal-concentration Bingham distributions take the same evaluation. Invalid
  concentration, degree and axis inputs now receive explicit refusals by name instead of a silent clip or a numerical
  failure.
- `ScannerSequence.select` slices every row-indexed concomitant record the accessors read (an ndarray phase, a
  flat phase, an array of positions), not only tuples and lists.

### Added

- **A pack's address names its commit.** `hf://owner/name@REVISION/path` reads a commit sha, a tag or a branch (a branch
  with a slash is percent-encoded, `feature%2Fx`); without `@` it is main, as before. One parser serves every route that
  takes an address: `ReplayPack.open`, `ReplayPack.load` (with and without `windows=`), `read_rpk` (which now also takes an
  `hf://` address), `hub.fetch`, `fetch_windows`, `fetch_tree`, `manifest` and `packs`, for the single-pack, the columnar
  and the time-segment layouts. A `revision=` beside an address that states another revision is refused by name (the
  same one is fine), and a `revision=` given for a local path or directory is refused instead of ignored.
  The opened pack states what it was read at in `pack.pinned` (repository, path, the full commit sha; `pinned.uri` is
  `hf://owner/name@<sha>/path`, which reopens exactly it), the same on every route and also when a branch or nothing was
  given. Every file of one open is asked for by that sha, so a branch that moves between two requests cannot mix two
  commits, and an answer that states another commit (`X-Repo-Commit`) is refused. The cache is keyed by the commit sha,
  and a full sha that is cached needs no network. `hub.packs` lists each pack by its pinned address.
- Three refusals, each naming the address: `UnknownRevision`, `NoSuchFile` and `PrivateOrMissing` (all `ValueError`s,
  under `HubError`; the Hub answers a private dataset and an absent one alike, and the message says so, names where a
  token is read from and whether one was found, and never shows it).
- **Refusals by name since 0.3.5, on routes 0.3.5 already served** (a read that 0.3.5 served may now stop with one of
  these, each named first in its message; none of these names exists in 0.3.5):
  - a partitioned phantom (`replay_weighted_voxels`, `phantom.partition`): `voxel_finer_than_certified`;
  - columnar packs (`ColumnarPack`): `per_pool_read_of_whole_cell`, `columnar_block_digest_mismatch`,
    `columnar_padding_nonzero`, `columnar_column_block_absent`, `columnar_column_codec_unsupported`,
    `columnar_column_layout_unsupported`, `columnar_bands_mismatch`;
  - a pack stored with subtractive host dither, read by `walker_phases`, `replay` and the field and position decodes:
    `host_dither_route`, `host_dither_record_unknown`, `host_dither_runs_invalid`, `host_coding_field_absent`;
  - the header columns a hub or remote pack references: `header_column_wrong_version`, `header_column_inline`,
    `header_column_missing`, `header_column_descriptor`, `header_column_sha256_mismatch`, `header_column_payload`;
  - the weights column of a seeded design: `design_mask_mismatch`, `design_table_mismatch`.
  The pack-opening refusals of surface relaxivity, a duplicate header key and a header against its file are named under
  Changed and Added below.
- Refusal names on routes new since 0.3.5 only (`dither_*`, `linked_channel_invalid`, `g_*`, `reuse_*` with
  `pore_outside_ladder`, `lamella_outside_ladder`, `sheath_*` and `pore_rotation_seed`, `surface_*` except the two on pack
  opening, `weighted_field_*`): see the module of each route (`dither`, `columnar_origins`, `g_pools`, `g_menu`, `reuse`,
  `surface_read`, `weighted_field`).

- Pack headers and metadata are parsed by ONE function, `dmipy_replay.replay.container.loads_header`, which refuses a repeated key by
  name (`header_duplicate_key: <path>`), an escaped spelling of a key included; a plain `json.loads` kept the last of two equal keys.

- Field scope for the orientation-average reads (`dmipy_replay.replay.orbit`). `field_scopes(pack)` declares each compartment
  `off`, `uniform` or `varying` from the pack's whole declared field structure: only the lumen of ONE isolated hollow cylinder (a
  source with one centre, one inner and one outer radius, summation `none` as the writer records a field without images, no cell side and no periodic axis, accepted as a STRICT schema of exactly the writer's record: the key set equals the writer's — an extra key such as `n_images`, `lattice_rows` or `series_order`, and a missing key, are both refused — and every value has its exact type, checked without NumPy coercion: a boolean is not a number, the centre is exactly two real numbers, `channels` is the writer's own channel list, `mean_subtracted` exactly false, `L` null, `periodic` three false booleans; matched by the walls' centres and radii, the
  wall impermeable and non-binding, the sheath the only magnetic pool) is `uniform`; a lattice, a strand superposition or any
  incomplete record is `varying`. `check_field_scope` refuses a field-active read of a `varying` compartment by name. A short spin
  echo is not field-free by itself: under the default `tol=` the resolved plan drops its field modes (0 of 16 on the committed
  short spin echo, zero residual) and the read is served, while `tol=None` keeps all 16 modes and the residual (0.00633306 rad) —
  the read is then field-active and refused on a varying field. What the default plan drops is a property of each read, not of
  spin echoes: a PGSE of 0.5 ms pulses 4 ms apart at b = 1e5 s/m^2, 3 T and chi_iso = -1e-6 keeps 9 of 128 modes (peak residual
  0.29 rad) and is refused on a varying field; `field_term_active` answers for the read as it resolves. The isolated-source schema
  takes exactly a finite Python `float` for the centre and radii (the writer's type: no int, NumPy scalar, `Fraction` or
  `Decimal`; refused by type before any arithmetic), and `ensemble` refuses non-floating input dtypes and values beyond the
  documented domain instead of clipping them (the bound is computed on the values the mean is).
  `phase_split(pack, build, bvalues, **read)` returns `(w, ew, M, Phi)`: the gradient-only phase vectors and the per-walker field
  phases, where the scope allows. **`phase_vectors` keeps its `(w, ew, M)` return and still refuses every field-active read**;
  the four-tuple is the new function's. `axial_read`, `full_read` and `ensemble` give the averaged reads with their standard
  error and an optional empirical-Bernstein bound (one-sided Theorem 4 at delta / 4 per tail; refused unless the returned value is
  the plain mean of the selected walkers, which it then is exactly: zero-weight rows of an unselected pool take no part, and equal
  weights normalised by their sum are averaged as the plain mean; `symmetry(pack, compartment)` judges only the pools the read starts in). The axis of an axial read is the declared axis in the frame of the phase vectors (`read_axis`: the stored
  frame, or the lab frame under `orientation=`); an arbitrary boolean walker mask or caller weights are refused, and a
  substrate declares a symmetry only where its walkers cannot reach the domain box (a reflecting or periodic square box has
  quarter-turn symmetry only, so free diffusion in a box declares none).

- `dmipy_replay.replay.odf_read`: the orientation-distribution read of a pack -- each walker's axially averaged
  kernel (:func:`dmipy_replay.replay.orbit.axial_orbit`, as a function of the cosine between the encoding
  direction and the fibre axis) convolved with any orientation distribution in spherical harmonics by
  Funk--Hecke, `odf_read(pack, build, bvalues, directions, fod, *, axis, trunc_tol=1e-9, eb_conf=None, **read)`.
  The ODF is a `dmipy_replay.replay.fod.FOD` (Watson, Bingham -- new `FOD.bingham(frame, kappa, lmax)` -- a
  measured FOD, or the isotropic powder), whose coefficients come from dmipy-analytic's own forms; a bare
  coefficient array is refused. The convolution sum's `l_max` is adaptive: the read chooses the smallest even
  order whose proved truncation bound -- dropping the orders above `L` moves a walker's read by at most
  `sum_{l>L} sqrt(4 pi/(2l+1)) |kappa_l| ||p_l||_2` (Cauchy--Schwarz and the addition theorem), the ensemble
  value by the `|ew|`-weighted mean of those -- meets `trunc_tol`, and returns the bound with the read
  (`ODFRead.bound`, `ODFRead.walker_bound`, `ODFRead.l_max`) alongside the value, its standard error and the
  optional empirical-Bernstein bound, all formed by the one shared helper `orbit.ensemble_read(w, ew, values,
  eb_conf=...)` from the per-walker values (`ODFRead.per_walker`). The kernel's Legendre coefficients are the
  closed form `kernel_coeffs(M, axis, lmax)` = `(2l+1) i^l j_l(|M|) P_l(axis . M/|M|)`, numpy alone. An axis
  density is antipodally symmetric, so only the kernel's even orders enter. The phases come from
  `orbit.phase_vectors` (the one band contraction), which refuses by name a read carrying a
  susceptibility-field term; `orbit.ensemble_read` is now also the error bar of the orbit reads' tests.
  Oracles: `kappa = 0` reproduces `full_orbit` exactly, `kappa -> infinity` approaches the undispersed
  `axial_orbit` read within the proved bound, and a measured FOD, an intermediate-`kappa` Watson and a
  Bingham match dense orientation quadrature per walker (`tests/test_odf_read.py`).
- `dmipy_replay.replay.orbit`: the closed-form symmetry-orbit average of each walker's phase read, `axial_orbit(M, polar_angle, *, axis)`
  (`exp(i cos(theta) M_a) J0(sin(theta) |M_perp|)`, a cylinder) and `full_orbit(M)` (`sin|M| / |M|`, a sphere), for the
  walkers' phase vectors `M`, which `phase_vectors(pack, build, bvalues)` forms from `ReplayPack.walker_phases` (the one
  band contraction) at the three coordinate directions. The mean over walkers of the average has the expectation of the
  mean over walkers of `exp(i n . M)` at one direction, with less variance. `tools/measure_orbit_variance.py` measures
  the saving on an isolated sphere and cylinder; `tools/make_orbit_packs.py` walks them. Both forms need numpy
  alone. `phase_vectors` serves the gradient term only: a read that carries a
  susceptibility-field term (`ReplayPack.field_term_active`, e.g. an unrefocused gradient echo with a tissue chi and a
  scanner B0) is refused by name, because that term is the same for every direction and `n . M` would count it `sum(n)` times.
- `mde(directions, delta, Delta, mixing_times, *, G=None, bvalues=None, dt, slew_rate=np.inf, timing=None, TE=None)`:
  multiple diffusion encoding, N >= 2 PGSE pairs (a direction, and optionally a `delta` and `Delta`, per pair) with a
  mixing time between each two, as a spin echo; family `'mde'`. `dde` (N = 2) and `tde` (N = 3) are special cases that
  keep their signatures, outputs and families. The docstring cites the DDE conventions of Shemesh et al., Magn Reson Med
  75:82 (2016) and says that "MDE" is this package's name for the N-pair generalisation. Tested at N = 4 against
  hand-assembled pairs (`tests/test_mde.py`).
- `dde` and `tde` take `slew_rate=`, `timing=` and `TE=` (defaults: square lobes, no budget, the smallest TE: the
  sequences built so far are unchanged). A finite `slew_rate` gives every lobe ramps of `|G| / slew_rate` on top of
  `delta`, and the b-tensor is the sum of the pairs' trapezoid b (`tests/test_pair_plan.py`); `tde(bvalues=...)` then
  solves each pair for the b asked for. `timing` is a `SequenceTiming` budget; `TE` a whole multiple of `dt`.
- `pgse`, `dde` and `tde` are one, two and three pairs of one plan (`SpinEchoPairs` in `sequences/assemble.py`): the
  ramps, the timing budget, the TE search and the grid are implemented once, and a test refuses a second definition of
  a pair. `pgse` is byte-identical to before; `dde` and `tde` are value-identical (the stored `G` differs only in the sign
  bit of zero samples, `-0.0` against `+0.0`, and every other field is byte-identical), swept in
  `tests/test_pairs_identity.py`.
- `ogse` (every shape) is a pair of the same plan: its lobe is the oscillating block, so the placement, the gap checks,
  the 180's window, the timing budget and TE exist once; the whole-lobe and sine whole-step rules stay in its sampler. Its
  outputs are byte-identical to before, in every shape (swept against the previous release in `tests/test_pairs_identity.py`).
  `sequences.assemble.SpinEcho` is now the one-pair `SpinEchoPairs`.
- The `dde`, `tde` and `mde` rules for a pair on a `dt` grid (whole steps, `delta <= Delta`, positive mixing, the 180 on a
  sample) are stated once, and one test refuses a builder that places a lobe or checks a gap of its own
  (`tests/test_one_plan_guard.py`).
- The `build_record` of `tde` and `mde` states each pair as assembled: `pair_starts_s` is the time of its first played
  sample (ramps, budget and TE included; a list of `N`, or `(n_measurements, N)` when ramps place a batch's measurements
  differently), `b_per_pair` the b of the samples it plays (stated for every slew rate, not only for a `bvalues` target;
  it was the closed-form square b, to which it agrees within 1e-7 relative).
- The `dde` and `tde` build specs carry `slew_rate`, `timing` and `TE`, so `instantaneous()` rebuilds the call it was given.
- `constant_gradient(G, T, *, n_echoes=1, refocus=True, allow_unrefocused=False, gradient_directions=None,
  n_t_per_echo=100)`: a steady gradient `G` (T/m) held from the 90 at t = 0 to the echo at `T`, the 180 at `T / 2`
  (the classic steady-gradient spin echo); `n_echoes > 1` is the Carr-Purcell / CPMG train of it over the total time
  `T`. `G` and `T` have no default; the axis defaults to z; the gradient has no ramps. Family `'constant_gradient'`.
  Oracles (`tests/test_constant_gradient_oracle.py`): free diffusion attenuates the echo by
  `exp(-gamma^2 G^2 D T^3 / 12)` (Hahn 1950, `exp(-(2/3) gamma^2 G^2 D tau^3)` at `T = 2 tau`) and the `n`-echo train
  by `exp(-gamma^2 G^2 D T^3 / (12 n^2))` (Carr and Purcell 1954); `refocus=False` (refused unless
  `allow_unrefocused=True`) is the free-induction decay, `exp(-gamma^2 G^2 D T^3 / 3)`. `seq.b()` follows the package's
  grid integral: a refocused echo to `2 / n_t_per_echo^2`, the unrefocused decay to `3 / n_t_per_echo`.
- `bssfp(TR, flip_deg, *, n_dummy, phase_increment_deg=180.0, TE=None, n_t_per_TR=40)`: balanced steady-state free
  precession, `n_dummy + 1` pulses at `TR` with an RF phase increment per pulse, read at `TE` (default `TR / 2`) after
  the last. Gradients balance over each TR, so the train's EPG has one coherence order. Family `'bssfp'`; the build
  record states the TR, TE, flip, phase increment, dummy count and the balance. `n_dummy` has no default (a steady
  state needs a few T1 of pulses). `dmipy_replay.acquisition.epg.bssfp_signal` plays the built train's RF schedule
  through the extended phase graph with stated T1, T2 and off-resonance. It agrees with the Freeman-Hill closed form
  (banding profile, with and without phase cycling) and with the Scheffler on-resonance form. `pathway_weight` refuses a
  `'bssfp'` sequence, whose readout is not a single pathway.
- `dde(n1, n2, G, delta, Delta, mixing_time, *, dt)`: double diffusion encoding, two PGSE blocks along `n1` and `n2`
  separated by a mixing time, with the 180 in the middle of the mixing time. Its b-tensor is
  `b1 n1 n1^T + b2 n2 n2^T` (no cross term) and it returns the same `ScannerSequence` as the other builders.
- `tde(n1, n2, n3, G, delta, Delta, mixing_time, *, dt, bvalues=None)`: triple diffusion encoding, three PGSE pairs along
  `n1`, `n2`, `n3` with a mixing time between each two (`mixing_time` is a scalar or a pair), the 180 at the centre of
  the middle pair. Each pair's amplitude is stated as `G` or as its `b` (`bvalues=`, with `G=None`). Its b-tensor is
  `sum_k b_k n_k n_k^T` (no cross term, no dependence on the mixing times). Family `'tde'`; `build_record` states the
  timings, the 180, TE and the b per pair as built. Refusals name `tde` and the argument.
- **More sequence builders.** `mgre(echo_times, ...)` builds a multi-echo gradient echo -- one excitation, a readout at
  each echo time; a route that reads one value per measurement refuses it by name (`multi_echo_read`), and
  `replay_bloch` reads each echo at its own time. `inversion_recovery(TI, TE=..., dt=...)` and
  `saturation_recovery(TS, ...)` prepare an inversion or a spoiled saturation and read after a recovery interval,
  which `replay_bloch` serves with the longitudinal recovery toward equilibrium (see the Changed entry above).
  `vfa_spgr(...)` builds a spoiled GRE train per flip angle, `B1Pulse.gaussian(...)` a sampled Gaussian pulse for
  finite-pulse preparations, and `ogse(..., shape="sine")` the sine OGSE option with its whole-step and grid
  rejection.
- **Additions to what can be read, route by route** -- distinct from changed numbers on an old supported pack:
  columnar origin runs, linked channels, subtractive host dither, sealed-pore and sheath reuse (`sealed_pore_reuse/1`,
  `myelin_water_reuse/1`) and verified seeded designs each open on the routes their module documents
  (`columnar_origins`, `dither`, `reuse`, `surface_read`, the weights design routes). Header columns and feature- or
  codec-gated pack layouts change which records open on which routes; the refusals named above say which.

## [0.3.5] - 2026-12-22

One correction, for finite RF pulses with a frequency offset (https://github.com/dmrai-lab/dmipy-replay/issues/86).
**Update dmipy-sim to 3.0.2 as well.** dmipy-sim 3.0.1 installs beside this version without a warning and still plays
the old carrier in its own Bloch engines.

### Fixed

- The sign of `offset_hz` changes: code that compensated for the old sign must stop doing so.
  A positive pulse offset now excites spins at a matching positive field offset. Even a single finite
  offset pulse could excite the wrong chemical species or select the mirrored slice when the spins had
  a physical offset of their own.
- Bloch replay now returns to the original frame at the end of each finite offset pulse. A following
  pulse could give the wrong signal when transverse magnetisation survived and the preceding carrier
  turned by a fractional number of cycles. The missing return had no effect for whole carrier cycles,
  zero offsets, instantaneous pulses, fully spoiled transverse signal, or the magnitude from a lone
  pulse in on-resonance water. A continuous carrier can be specified through the starting phase of each pulse.
- Imported Pulseq files with an off-resonance pulse were affected by both faults (off-centre slices, fat saturation):
  https://github.com/dmrai-lab/dmipy-replay/issues/86. A Pulseq file with an off-resonance pulse now starts at that
  pulse's beginning, so its time axis and walked duration are longer by up to half the pulse. That bound is the
  excitation pulse's own: an earlier off-resonance preparation moves the clock to its own start, which can lie more
  than half the excitation pulse away (a 0.8 ms preparation starting 2.24 ms before the excitation centre shifts the
  clock by 2.24 ms), and an explicit `readout_s` interval and the b-value can move with it.

## [0.3.4] - 2026-12-07

### Fixed

- A row with no built pulsed pair (a b = 0 row) states the BUILT timing of the rows that share its declared pulse, so
  every row of one declared pulse states one `delta` and one `Delta`. 0.3.3 stated the declaration there, which differs
  from its siblings' built timing (for a 12 ms square PGSE at the default step, 12 vs 11.936937 ms). A consumer that
  groups rows by their stated timings then moved the b = 0 shell, for example from first to last in a shell table.
  The build record names the row the value was taken from (`from_row`). The declaration is stated only when no row of
  that pulse was built. The played waveforms are unchanged.
- OGSE b = 0 rows state a finite `Delta`. Since 0.3.2 an OGSE built without a declared `Delta` stated NaN there
  (a b = 0 row has no gradient blocks to measure), and a consumer grouping rows by their timings put those rows into
  the wrong shell. `ogse` now always declares `Delta` (the block-onset separation, gradient duration plus gap), so
  those rows state their siblings' built value.
- A built timing that is not finite and has no declaration is refused, naming the rows, instead of being stated.

## [0.3.3] - 2026-12-07

### Fixed

- A row with no built pulsed pair (a b = 0 row, or any row whose waveform has no two lobes along its direction) states
  its DECLARED `delta` and `Delta` (and the same in `delta_built` / `Delta_built`), never NaN. 0.3.2 stated NaN there,
  and a consumer that reads `delta`/`Delta` on a q = 0 row produced a non-finite signal for the whole acquisition. The
  build record names each such row: `timing_adjustments` entries with `built: null` and
  `note: "no built pair: declared timing stated"`. The played waveforms are unchanged.

## [0.3.2] - 2026-12-07

- Pulsed encodings now state the built half-amplitude width as `Encoding.delta` and the separation between
  half-amplitude onsets as `Encoding.Delta`. OGSE measures the onsets of its two encoding blocks. The build record
  lists declared timings that differ by more than 1 ns, with the measurement row, declared value, built value
  and signed difference in seconds.
- With the default 1,000 samples, a square PGSE declared at 12 ms / 40 ms with TE = 75 ms and b = 1,000 s/mm²
  states 11.936937 ms / 39.939940 ms (−63.063 µs / −60.060 µs), q = 26,540.1600 m⁻¹ and b = 1,000 s/mm².
  At the default 200 T/m/s slew limit, the same prescription states 12.000000 ms / 40.090090 ms and
  q = 26,493.1988 m⁻¹. The existing waveform, q, b and b-target solve carry over from 0.3.1.
  For this square PGSE, the stated b exceeds `(2πq)² (Delta − delta/3)` by about `4.4e-6` relative.
  On each lobe step the trapezoidal rule for the squared moment adds `dt (2πq / N)² / 6`,
  where `N = delta / dt` is the number of steps in one lobe. Summing both lobes gives the relative
  quadrature tolerance `dt² / [3 delta (Delta − delta/3)] = 4.376693e-6`.

## [0.3.1] - 2026-12-05

**In plain words.** A patch release. Reading a large pack's whole grid no longer needs more memory than a laptop has, and
its result no longer depends on how the reader splits the work.

- **Columnar images size their reads by memory.** `image()` and `image_study()` use an estimated working-memory
  budget of 2 GB (2,000,000,000 bytes). Raise `memory_budget_bytes` to fetch larger groups, or set `chunk_rows` to
  choose the row count directly. A single voxel/pool run can exceed the estimate.
- **An image no longer depends on how its rows were fetched.** Each voxel's pools are summed separately and added in
  pool order, whatever the chunk size, so `image()` and `image_study()` return the same bits for any `chunk_rows` or
  memory budget. Compared with 0.3.0, some image values change in their last bit (at most 2.2e-16 relative on the test
  fixtures); per-walker reads and certificates are unchanged.
- **An object or phantom whose header lists a feature this reader does not implement is refused by name**
  (`feature_not_supported`, naming the features and the reader's version), on every open route and before any data is
  read; this release implements none (the first is `sealed_pore_reuse/1`). The header's `requires` absent or `[]` reads
  as before; a `requires` that is not a list of strings is refused by name (`requires_invalid`).
- **A columnar layout of an unknown format is refused by name** (`columnar_format_unsupported`, naming the value and
  the formats this reader implements, `shard_set/1`) on every open route and before any column is read, so it can no
  longer skip the `shard_set/1` checks; a layout without `format` (the voxel-major layout) reads as before. A time-segment
  layout of another format is now refused by name too (`time_segments_format_unsupported`).
- **A malformed walker span in a weights design is refused by name** (`weights_header_field_invalid`), never with a
  `NameError`, wherever it is checked.
- **The README's first example shows how to read a pack you built yourself**, which states no certificate:
  `read_rpk(path, allow_uncertified=True)`. A published, certified pack needs no opt-in.
- **A b-value the scanner can play is no longer refused by the b-target builder; the solve is bracketed and
  converges.** A b above what the timing can reach within the slew limit is refused by name, with the largest b that
  builds.
- **A weighted read of a certified columnar object is refused by name where its floor exceeds the limit its certificate
  promises** (`weights_floor_exceeds_maximum`; `certificate.json` `figures.sd_limit`, read when the layout is opened). A
  certified columnar object whose certificate states no `sd_limit` has its weighted reads refused by name
  (`weights_certificate_limit_absent`). `floor_max=` may tighten the limit, never loosen it. A certified `.rpk` header
  states no per-voxel limit, so 0.3.1 refuses none of its reads for the floor: `floor_max=` is its only limit, as it is
  an uncertified pack's. A read whose k-hat equals its threshold is now refused, as the card's "k-hat < 0.7" states.
- **A weighted read inside a certified columnar object's declared range is served by its certificate's own rule.**
  It is served if and only if all three hold:
  - (a) its predicted variance factor `v_raw`, by the certificate's own estimator at the read's walker count, is at most
    the certificate's line `n_v × sd_limit²`;
  - (b) its k-hat is below its threshold;
  - (c) its floor is at most `sd_limit`.

  Above the line the read is refused by name, `weights_variance_exceeds_budget` (same name and meaning: the variance
  is over its budget, and for these objects the budget is the certificate's line). Each plan states `v_raw` and
  `v_line`, k-hat and its threshold, and its floor and `floor_max`, each with its source.

  The previous gate, `2 × v_raw <= v_budget <= BUDGET_MAX` (10), had a hidden factor of 2 and refused the certificate's
  own worst cells (`v_raw` 8–9 against a line of about 9.1–9.4). For these objects `v_budget` no longer serves or
  refuses a read. It is still refused above `BUDGET_MAX`, as before, and stated on each plan.

  A read composed on a columnar layout (`open_weights` and `voxel_plans`) passes the layout's `certificate_limit`; a
  read that does not pass it keeps the stricter old gate. `.rpk` reads (certified or not) and uncertified reads keep
  `2 × v_raw <= v_budget <= BUDGET_MAX`: they state no `sd_limit`, so they have no certificate line.
- **Served weighted plans with k-hat in [0.5, 0.7) carry a `heavy_tail` label** per observable, qualifying the floor as an estimate because the weight variance is infinite.
- **Weighted reads outside the declared permeability range are refused by name** (`weights_target_outside_declared_range`) for certified packs. Passing `allow_uncertified=True` on the read serves eligible extensions with `certified=False`.

## [0.3.0] - 2026-12-05

**In plain words.** This release reads the trial record of a pack: a pack walked once can be read at another membrane
permeability, without walking again, within the range the reader serves; outside it, the reader refuses by name. It reads
the published columnar object of a pack (one directory or Hub prefix holding every walker, voxel by voxel) together with
its certificate members, and it checks every name, shape and limit the format states before it reads any tensor.

**Stated limitations of this release** (the format's MUSTs are all enforced; these SHOULD-level items are not yet):
- A tier flagged false but stored outside C5 is ignored, not refused.
- Refusal coverage of retired legacy header keys is partial.
- A malformed capped-certificate body is refused, but the message is generic.
- A plain open of a columnar object does not validate every sidecar file in full; the published member list
  (`members.json`) and the release checks do.
- The descriptor schema is not yet complete, and stream framing is not strict for every lane.

The entries below list the changes in detail.

- **Weighted replay at a target permeability.** Read the stored membrane-trial column for a whole
  pack, by starting voxel, or in source walker order from a columnar layout. File and columnar
  readers require a certified per-voxel floor and grid. Explicitly admitted packs carry the
  `"uncertified pack"` advisory on plans, views, and exports.

- **A time-segment image takes one B0 direction per measurement row.** `TimeSegmentLayout.image(..., b0_direction=...)`
  accepts an `(n_rows, 3)` array of unit directions, one per measurement row of the sequence, alongside the single unit
  vector `(3,)` it took before (unchanged): the field contraction's coefficients become an `(n_rows, n_stored)` matrix
  (`iso_weights` and `q_of_H` of each row) and row `m`'s field phase is `sum_c coef[m, c] channel[w, c]`, formed in the
  same pass as the gradient phase on every backend (numpy, JAX, torch), so a rotation series with B0 fixed in the
  scanner costs one data pass instead of one per angle. A 36-row sequence imaged at 36 directions in one call is
  bit-equal, row by row, to 36 single-direction calls; a row count that is not the sequence's and a direction row that
  is not unit length are refused by name. `tier_maps` still takes one direction (its maps are over the walk, not per
  measurement row).
- **The columnar reader opens a shard-set layout.** A view of `open_columnar` carries each events stream the layout
  stores (`<c>_events_count` per row, the records `<c>_events_*` with their `count` and `offsets_dtype`, the record
  offsets in `index.rows[*].events`) as a pack holds it: the records of the rows read, one byte range per record column
  per row range, and `<c>_events_offsets` from 0; a range that starts between the index's offsets reads the counts it
  needs. Index rows that state no `pool` are read, and `view(pools=...)` keeps those pools' rows by the per-row
  `comp_static` column. A certificate with no `per_voxel.floor_median` that names it under `fidelity.absent` opens with
  `floor` None and `floor_absent` that entry. Planning on such a layout (`plan`, `bands_for`, `modes_for` on a field
  term, `image`, `image_study`, `truncation_budget`) is refused by name (`plan_needs_voxel_floor`) and does not fall back to
  `fidelity.floor_max`: a voxel's floor is larger than a shard's, so that floor would choose too few bands and the
  stated error would not hold. A caller who states a floor (`floor=`) is planned against it, and the plan records it
  as the caller's (`floor`, `floor_source`; a plan on the layout's own per-voxel floor carries neither, as before);
  a plan of a layout with events streams states their bytes (`events_bytes`, from the index's offsets, and
  `events_bytes_source`; None, and not in `bytes`, where the index states no offset at a range's edge); a view that plans nothing (every stored band) opens and reads. `image`
  returns a NaN floor where no per-voxel certificate is stored. A certificate that neither states the floor nor names
  it absent is refused by name.
- **The Bloch route states its longitudinal model.** `replay_bloch` (numpy and JAX) multiplies each walker's `M_z` by
  `exp(-dt / T1)` per piece, the MT bound pool's by `exp(-dt / T1_bound)`, and adds no recovery toward equilibrium;
  a walker starts at equilibrium. Its docstrings say so and state the size of the omitted recovery on the reads it
  was measured on: none on an ideal 90-180 spin echo; about 1e-2 on an unencoded stimulated echo and from about 2e-4
  to 7e-3 on an encoded one, depending on how far the walkers are spread; the whole signal on a repeated excitation
  train.
- **A built pulsed pair states the timings it plays.** `Encoding.delta_built` and `Encoding.Delta_built` (seconds per
  measurement) of a `pgse` or `pgste` sequence are its pair as built, read off the stored samples of the effective
  gradient (`sequences.assemble.pair_timings`): the mean half-amplitude width of the first two lobes and the separation
  of their centres, by linear interpolation at half each lobe's peak; NaN on a row with no pair. `Encoding.delta` and
  `Encoding.Delta` are the nominal timings the builder was asked for, unchanged (`pgste`: `Delta = delta + TM`, edge to
  edge). Every other family, and `from_waveform`, states None for the built pair.
- **The time-segment read path refuses a waveform the stated slew cannot play.** `TimeSegmentLayout.fit`, `image` and
  `delivery` refuse a sequence whose played gradient steps faster than the slew limit they are given, by
  `ScannerSequence.check_slew` (the measurement, the axis, the step and the limit named). The limit is the call's
  `slew_max=` (T/m/s, one value or one per axis), else, for `delivery`, its scanner's `ScannerLimits.slew_max`, else the
  layout manifest's `source.envelope["slew_max"]`; with none stated no slew is checked. A delivery given a scanner now
  refuses a waveform that scanner's slew cannot play (a square pulse, for example); an idealised waveform is delivered
  by stating limits without a slew, `dataclasses.replace(limits, slew_max=None)`.
- **Every builder plays within the slew it is given.** At a finite `slew_rate` no step of a built sequence's played
  gradient, on any axis, exceeds the slew (`ScannerSequence.check_slew` refuses one that does, `ScannerSequence.peak_slew`
  reports the steps; every builder applies the check), for every ramp length, a ramp shorter than one step included:
  a ramped lobe keeps every sample whose mid-step lies inside its span, a train of lobes is one sampled waveform, and a
  self-refocusing pair is a lobe and its exact negative starting on the first step after the first lobe's ideal end
  (an axis pair is less than one step longer than its ideal). A ramped lobe's area is its ideal area to within
  `min(1, dt / (4 eps)) g dt`. An automatic `TE` at a finite slew is `minimum_te` (the continuous floor) extended by the
  fewest whole steps at which every block fits whole; an explicit `TE` that leaves a gradient-echo block less room is
  refused by name. `Encoding.qvalues` of a built sequence is the largest `|q(t)|` its effective gradient reaches along
  the measurement's direction, from the built samples (`assemble(state_q=)` in place of `q_width=`). The stated q
  changes: a ramped pulsed pair by the built area and amplitude (`pgse` 9 / 29 ms, b 7.5e9 at 600 T/m/s: +2.1e-5; the
  old nominal value exceeded the old built lobe by 1.7e-4). The switch also changed q in the square limit
  (`slew_rate=np.inf`), where it uses the whole-step lobe (up to one step of the lobe, -2.6e-3 for `pgse` 9 / 29 ms).
  For `cpmg` and `splice`, q changes with their ramps (-8e-3, -3e-3). For trapezoidal
  OGSE from `g sigma` to one lobe's q (about `1 / (2 f sigma)` of it: 5.11e4 -> 6.22e3 /m at 100 Hz, 40 ms); the cosine
  OGSE from `g sigma` to about a quarter period's (4.26e4 -> 7.04e3 /m at 50 Hz, 20 ms). The one reader of
  `qvalues` in the package, `set_b`, scales whatever is stated and is otherwise unchanged.
- **The `bound` column is read** (RPK.md 5.3, 6.5, 8.8). A pack that carries the C1 `bound` occupancy column is replayed with
  the joint occupancy `f_bound = b`, `f_g = (1 - b) [comp = g]` and the rate `R(t) = sum_c f_c(t) R_c`, exact over the runs of
  both columns, by `ReplayPack.replay`, `walker_signals`, `walker_phases`, the study route (`walker_primitives` holds one
  extra exposure column for the bound pool; `Primitives.signals` applies its rates) and `replay_bloch`. The occupancy columns
  the client reads are `comp` and `bound`. The bound pool's parameters are explicit keyword arguments: `T2_b` and `T1_b`
  (seconds) of `replay`, `walker_signals`, `walker_phases`, `replay_bloch` and `Primitives.signals`, and `delta_omega_b`
  (rad/s) of `replay_bloch` only, each required and refused by name on a pack that carries the column and refused on a
  pack that does not; there is no default. A pack without the column reads exactly as before on the scalar routes.
- **The Bloch route reads the exact occupancy runs of each piece** (RPK.md 9.5.7, 6.5). Each piece of the walk (the block
  grid cut at every RF instant) takes the occupancy of its own interval, the sum over the runs of the overlap of the run
  with the piece times the run's occupancy: a walker that changes pool inside a block spends each side of the change in its
  pool, and a block that a pulse splits is split at the pulse. Before, the label at each block's end was applied to the
  whole block. The propagators (`replay_bloch`, `replay_bloch_jax`) take `comp_traj` `(n_walkers, n_pieces, n_pools)` and
  `bound_frac` `(n_walkers, n_pieces)`, each the average over the piece of its pool's occupancy
  (`compression.occupancy_pieces`); the per-block-end spelling is removed. A walker with no occupancy event in the read
  window `(0, TE]` reads as before, bit for bit; a walker with one changes. The longitudinal relaxation of the propagator is
  unchanged.
- **A wall that binds states its bound pool's mean dwell** (`Wall.mt_dwell`, a `Dwell` of seconds per side).
  Stated exactly when a side's `mt_reactivity` is positive, positive on each side that binds and
  0 on each side that does not, refused by name otherwise; a time, so `SubstrateSpec.scaled` keeps it. A wall that
  binds nothing writes none: every existing spec reads and writes as it did.
- **A time view at any diffusivity** (`ReplayPack.at_diffusivity`, `Tissue(D=)`, `Tissue(kappa=)`): a view at
  `a = D / D_walk` is the walk at the mapped request -- `G(t)` on the view is `G(t' / a) / a` on the walk, `B0 chi` is
  `B0 chi / a`, `rho2` is `rho2 / a` -- so its envelope is the walk's moved by `a` (`band_hz` and `G_max` times `a`, and a
  slower view's `chi_max` times `a`) and every request inside it is certified by the walk's own terms. A slower view
  (`a < 1`) is served: its band is `a` times the walked band, and a waveform beyond it, a gradient beyond `a` times
  `G_max` or a field scale beyond the moved one is refused by name, the refusal naming the view.
  `provenance.diffusivity_scaled` records `a` cumulative over repeated views.
- **Filter-exchange imaging** (`sequences.fexi`, `fexi_protocol`, `fexi_bvalues`): FEXI as one `ScannerSequence` -- a
  bipolar filter, a crusher, the store, the mixing time `t_m`, the recall, a crusher, a bipolar detection; three 90s and
  no 180, each block refocused on its own, the crushers declared before the store and after the recall to select the
  stimulated echo. `b_f` (the filter's b) and `bvalues` (the detection's) per row, realised exactly; `fexi_protocol` is
  the filter off and on at every mixing time and detection b-value (one sequence per mixing time); `fexi_bvalues` reads
  each row's two b-values back off the object and refuses a sequence whose encoding runs across the storage (a PGSTE).
- **A wall's permeability per instance and over time** (`spec.substrate.PermeabilityTable`, `Wall.permeability_table`):
  piecewise constant in time, one value per instance of the wall's surface in each row and each crossing direction.
  The validator holds it to its shape (positive, strictly increasing breakpoints; one row per interval; one value per
  instance) and the wall's `permeability` to its largest value per direction; `SubstrateSpec.scaled` multiplies its
  values as rates and keeps its breakpoints. The schema carries it.

## [0.2.0] - 2026-11-02

dmipy-replay turns a replay pack into a signal or an image: the signal side of the dmipy ecosystem. NumPy at its core,
no walk, no GPU. [dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) walks the substrates and produces the packs; this
package reads them.

- **Packs.** The Hub client (a dataset revision pinned once, sha256 checked against the manifest, ranged HTTP reads), the
  `.rpk` container and one `ReplayPack` class (`ReplayPack.load` / `.open`, `read_rpk`, `RemotePack` for a pack read by
  range), and `plan` / `truncation_budget` to state a read before any band is decoded.
- **Replay.** Any gradient waveform, with tissue (T2, T1, surface relaxivity, susceptibility), field strength and
  orientation as knobs; `replay_bloch` for RF schedules and B1 scale; RF trains as sums of coherence pathways.
- **Orientation distributions.** `pose_response` and `pose_series` expand a pack's response over every pose in the real
  Wigner basis (`so3`); a `Distribution` (axis, Watson, Bingham, uniform) or an `FOD` composes against it. A `Study`
  replays a protocol on several tissues and scanners from one read.
- **Images.** `dmipy_replay.phantom` composes packs into a voxel grid, or cuts one walk into it (`Phantom`, the `.rph`
  file), with a machine's own field, gradient non-linearity and concomitant fields per voxel. The columnar and
  time-segment layouts read a whole grid of voxels by reference. JAX and PyTorch run the image routes where stated.
- **Acquisition.** `ScannerSequence` with the sequence builders (`pgse`, `pgste`, `ogse`, `cpmg`, `splice`, `gre`, `ste`,
  `pte`), the Pulseq reader (formats 1.4 and 1.5), `from_btable`, the cited scanner catalogue (`ScannerLimits`) and the
  substrate and tissue specification.
- **The guarantee is one `Envelope`.** A pack states what it is certified for in physical terms: the temporal band, the
  per-axis `G_max`, the field strengths, the susceptibility scale, the refocusing depth and the surface relaxivity.
  `envelope_of(scanner)` gives a scanner class's envelope. Every replay route refuses a request outside the envelope by
  name, and a pack that states none.
- **The forms are dmipy-analytic's.** The physical constants (`GAMMA`, `GAMMA_BAR`), the real spherical-harmonic basis, the
  Watson and Bingham forms and the extended phase graph are [dmipy-analytic](https://github.com/dmrai-lab/dmipy-analytic)'s,
  and dmipy-replay imports them. The moved names are refused by name with their new spelling (`dmipy_replay.GAMMA` says
  `from dmipy_analytic.constants import GAMMA`, and the moved names of `constants`, `replay.so3` and `acquisition.epg`
  each say theirs), and `math.sh_analytical` and `acquisition.epg_state`, which moved whole, are gone.
- **Refused by name.** A pack written by an older producer (re-walk it: a pack is never converted) and a tier the pack
  does not carry.
- **Names.** A sequence's b-value and b-tensor are `seq.b()` and `seq.btensor()`; `calc_b` and `calc_btensor` are refused
  by name. The substrate spec's pool is `PoolSpec`, and the source of a columnar layout's bytes is
  `columnar.ColumnSource`; `Pool` and `Source` are refused by name with the new spelling.
- **Pairs with** dmipy-sim 3.0 (the producer of packs). It depends on dmipy-analytic `>=3,<4`, which imports with NumPy
  alone. Python >= 3.10, NumPy >= 2.0; the extras `pose` (SciPy, threadpoolctl, `dmipy-analytic[special]`), `jax`, `torch`
  and `all` open the routes that need them, and a route whose extra is missing is refused with its `pip install`.
- **Licence** Apache-2.0 for the code; each pack states its own terms in its header.
