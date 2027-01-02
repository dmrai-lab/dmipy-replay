# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `pack.replay_as_it_comes(sequence, error=...)` answers from the first molecules on: each answer is the signal of all molecules read so far with its standard error, the megabytes and the seconds. Of a file on the Hub opened by reference the next portion is fetched meanwhile, and no more than the error asked for needs. Where the portions of a walk differ by more than chance it says so and reads to the end.
- `ScannerSequence.stack(sequences)` puts sequences of one timing together, what `select` takes apart; what does not belong together is refused by name.
- A pack asked for waveforms one at a time, or for one waveform at many tissues or fields, says so once, with the call that asks for all (`OneAtATime`). With `DMIPY_REPLAY_TALLY=1`, or a file's name, each pack's calls, waveforms, seconds and bytes unpacked are written when the program ends, one line of JSON a pack.
- `walker_signals` takes a `Protocol`, sequences of several echo times: one weight and one signal for every walker and measurement.
- Idealised pulses and a wall that takes signal are read together where the walk holds both exactly: `tissue=Tissue(rho2=...)` beside an idealised waveform. In an ordinary pack that is the start of the walk and the ends of its stored windows; in a pack that stores places and contact at listed instants, those. Any other instant is refused and the nearest is named. What the walk's own step may cost at the wall is stated. Without a wall every read keeps its bits.
- A file whose contact limit is nought may say why (`provenance.wall_contact`); every read of a wall, of binding and of a wall's limit then gives that sentence, `wall_contact_not_kept`.
- Wall contact stored as a running sum (`contact_sum`) is read: the contact in whole units at stated instants, one sum for each face of a wall, each read at its own diffusivity. It serves closed walls: single pores and closed cells. Surface relaxivity is read from it in `replay`, `replay_bloch`, studies, views at another size or diffusivity, and by address. A wall stronger than the file promises, a gate that changes between two instants where the straight line between them does not hold, and two relaxivities asked of faces stored as one are refused by name. Files with the older sine bands read as before, bit for bit. The binding read takes sine bands only.
- `replay.gradient_limit`: the strongest gradient a walk of one closed pore carries, from its bands, the rounding of its places and the step of its walk. `largest_gradient(pack, error)` is the length of the gradient's vector in any direction, `largest_per_axis(pack, error)` the number all three axes may play at once, which is what a header's `G_max` states. A file may state both, the length as `acquisition.G_length` of `fidelity.carries`: a read then passes when every axis is within `G_max`, or the vector within the length at every instant. A header's `G_max` is often the scanner the walk was ordered for, and the file may carry far more.
- Add [reversible binding](docs/binding.md), `pack.replay_binding`: free, bound and total magnetisation with exchange at a wall, relaxation, recovery and RF pulses, read from a walk without binding and at no added bytes. A pulse is played exactly between a walker's binding events, so a long weak pulse at any offset (a Z-spectrum) costs no more than a short one. Served for the cells it was measured on, refused by name elsewhere.
- The binding read takes one water of a tissue at a time (`compartment=`: the axons, the sheaths or the water between), each with random draws of its own. Pulse trains are served on planes to `kappa R/D = 5`, in sheaths and packed axons to 1, and between packed axons to `4.17e-4`. **Narrower than before:** between cylinders of different radii the bound share is served to `kappa R/D = 1` by the largest radius, where it was the smallest.
- The download cache keeps a file by its content: a file the Hub states a sha256 for is stored once under that digest and linked from each revision's folder, so a new revision of a dataset downloads only the files that changed; every such file is checked against the digest once, when it arrives, and refused by name when it differs. The digests are one small request per revision, kept beside the cache, so a pinned revision already read needs no network. Files the Hub states no sha256 for (small text files) stay by revision, and folders written by earlier versions stay readable. `DMIPY_REPLAY_CACHE_MAX_BYTES` limits the stored files in bytes (default: no limit; the least recently read leave first, never a file in use); `python -m dmipy_replay.replay.hub_cache info` shows size, files and oldest read, and `... clear` empties the cache. Nothing is deleted without the limit or the command.
- `pack.displacements(t1, t2)` returns every walker's displacement between two stored instants, in metres, for one water or all; `displacement_moments` averages the same rows, by the walkers' weights.
- Stored position-integral reads return a walker standard error for each idealised pulse or square-lobe waveform, accept batches of waveform dictionaries, and select pools by name or id.
- A pool of a substrate spec may live on a wall's surface instead of in a volume (water between two myelin lamellae): `on_surface` names the wall and one of its instances, or `"all"`. Such a pool states its own diffusivity and no `water_fraction`, no wall names it as a side, and it is seeded alone by the new rule `uniform_by_area`, under which every walker counts alike and `seeding.weights` is not stated. A declaration that describes no walkable surface pool is refused by name (`surface_pool_declaration`, `_volume`, `_wall`, `_kind`, `_instance`, `_seeding`, `_axis`, `_domain`). The one surface kind is the straight cylinder. A spec without such a pool serialises byte for byte as before.
- A substrate spec may state the supported limits of its physics beside `validity` (the optional `limits` block: `max_field_T`, the largest field at which the substrate's susceptibility is to be read, and `max_surface_relaxivity_m_per_s`, the largest surface relaxivity to be read on any wall — one number, or one per wall by name). The spec's own values may not exceed its limits and a limit without the physics it limits is refused by name; a wall's own relaxivity may be 0 and is then set at the read, up to the limit; a spec without the block serialises byte for byte as before; `envelope_part_of` gives the part of an envelope that follows from a spec (the field limit as the one maximum field strength with the pools' largest susceptibility, the relaxivity limit), which a read beyond is refused by.
- A substrate spec may state `limits.wall_exchange_time_s`, the inclusive range in seconds for the exchange time of a wall. It takes one pair for all permeable walls or a pair for each permeable wall by name. The walls themselves may state another permeability: a pack may be walked at one and read at another. Released readers that do not recognise the key refuse the spec on load. A view at another diffusivity states the walls it realises: the permeability table and its times now move with the clock, as the constant permeability did, and so do the walls of an idealised-pulse pack.
- `walk_needs` plans one walk for several acquisitions, including exact idealised cut points. `scaled_sequences` maps sequences at several diameters onto a reference cell.

- `displacement_moments` reads D(t) and K(t) at stated times from the stored position bands as well as from the exact column: a pack without the column, or an instant the column does not hold, is answered from the bands (`source` is `"bands"`; where the column holds both instants it is read as it is, adds no term, and says `"column"`). The position lacks the bands above `K`, so the variance of the stored band `k` is read as `1 - a / sqrt(k)` of the free value, `a` from the spec's wall where it declares one (cylinder, sphere; `a = (S / n V) sqrt(D T / 2 pi)`) and fitted on the stored bands `K/2 .. K` less their rounding otherwise, and the variance of the bands above `K` is added to the difference of the two positions per walker. The result carries the added term (`added_msd`, `added_share`), both values of `a` and their gap. A pool is picked by name or id. A read whose `a / sqrt(K)` is above 0.3 (`max_a_over_sqrt_k`) is refused by name (`band_moments_wall_near`); K is the middle of its values with and without the term, with half their distance as `K_model_error` beside the walkers' scatter `K_se`; it is served up to a share of 6 % and refused by name above it (`band_moments_kurtosis_term`), or left out with `kurtosis=False`. See `docs/ideal-pulses.md`.
- `displacement_moments` counts the pack's walker weights (`spin_weights`): weighted means for the second and fourth moments, MSD, D(t) and K(t), their errors by the weighted walker estimate, and a walker of weight zero does not count (`n_walkers` counts the rest). Walkers that weigh alike read exactly as before; a negative weight, or no walker of positive weight, is refused by name (`position_integrals_weights`).
- Idealised pulses read from a stored column of instants and stretches (`docs/ideal-pulses.md`): signal, displacement moments D(t) and K(t) with standard errors, named refusals, and the views carrying the column.
- A pack may store the ordinary position bands beside the column (the column is the default, the bands are stored when asked for): an idealised sequence reads the column, a finite gradient the bands exactly as in the same pack without the column, the result's plan names the source that answered, and every view moves both halves together.
- Orbit and orientation-distribution reads take `axial_diffusion="free"`: the motion along a sealed straight fibre is read as free diffusion in continuous time inside the angle average, replacing the walk's own axial motion, so no step law is asked of the header.
- The default CPU thread cap only lowers: with no argument and no `DMIPY_REPLAY_CPU_THREADS`, each BLAS pool and torch keeps the smaller of the default and the threads it has now, so `OMP_NUM_THREADS=1` stays at one thread through the first read; an explicit count, by argument or by the variable, holds up or down.
- Reading the places or the contact of the walkers at many instants, as `replay_bloch` does for a finite pulse, takes one matrix product for all bands in place of a sum over them: 12 to 25 times faster on one thread for 256 bands (1,000 walkers at 8,000 instants: 24 s to 2 s). Places move by 2e-20 m at most.

### Changed

- A `.rpk` on the Hub opened by reference (`ReplayPack.open`) may state its limits per axis and may be stored with zstd, as all recent walks do and are; both were refused. Its reads are held to those limits as in memory, before a byte of the walk is fetched. Byte ranges are asked for side by side.
- A `Protocol` goes through the walk once for all its echo times. What the gate does not change is held from call to call: the field, put together for the direction asked while it is unpacked, and the rounding of the contact. On a walk of 22,000 molecules with a field and a wall: the first read 6 s where it took 11 to 14, 172 MB held where it was 761; fifty echo times 0.9 s.
- What a pack unpacks is held beyond 1 GiB while as much memory as all packs hold together stays free, the limit of a container or a job counted. Where a walk does not fit, the pack says so once (`UnpackedAgain`); until now it was unpacked at every call in silence.
- A field unpacked whole is found again by a read of its first modes in a walk joined from pieces; such a walk was unpacked twice.
- The binding read finds the instant of a crossing from a small transform and one cell of the curve, and takes 4,096 molecules through a train of pulses together: a draw of 1,000 molecules through 30 pulses, eight windows of 476 bands, 10 s where it took 32 to 36.
- A read with a wall that takes signal says what the storage of the contact may cost it, `plan.contact_error`, and takes the foretold brightening by the rounding out where that leaves less than it takes, `plan.contact_taken_out`. On a walk whose contact is stored in 3 bits, a wall of `rho r / D` 2.6 reads within 0.001 of the exact series where it was 0.033 too bright. Reads whose contact is stored deep enough keep their bits. A wall at which the statement would be as large as the signal is refused by name, `contact_rounding_too_coarse`.
- `pack.limits` gives, limit by limit, what the file carries, at which error, and what it was ordered for; `"not stated"` where the header is silent.
- The binding read unpacks a walker's contact only in the windows where its next binding falls, which the exact ends of the windows tell, and keeps its work memory from walker to walker. On a walk of eight windows of 476 bands a draw takes a third of the time; no number moves.
- `replay` takes many waveforms of one call that are sums of a few, such as strengths of one pulse, angles between two blocks or directions in a plane, at the cost of the few, and projects every waveform on the stored bands several times sooner. 245 waveforms of two blocks on a walk of 34,380 molecules: 1.8 s of processor time for 15. Each signal keeps its error and its refusals; a phase moves by no more than the rounding its waveform already has, so a signal may differ by some 1e-8 with the waveforms it is asked together with. Ask them in one call and on one time grid.
- An orbit average (`axial-orbit`, `full-orbit`) of waveforms of one call that are multiples of a few, such as strengths of one pulse pair or directions in the plane across a fibre, multiplies the walkers with the few alone. Its blocks are counted in values and not in walkers, so that thousands of waveforms no longer make every temporary fresh memory. 2,632 waveforms, 329 pulse pairs at eight strengths, on a cylinder of 34,380 molecules: 9 s of processor time for 100. Signal and `.se` keep their values within the rounding of the waveforms' samples. Used from 16 waveforms, where at least half have another they are a multiple of, and where no susceptibility phase and no phase along the axis stands beside it. Ask them in one call.
- The plain read (`naive`) does the same for waveforms that are multiples of a few, and forms the signal a few waveforms at a time. The same 2,632 waveforms, on a cylinder of 34,380 molecules: 10 s of processor time for 50.
- `pack.license` gives the terms the walk may be used under. It gave the licence of the shape that was walked, which is another one and often wider; that is now `pack.source_license`. A header without the walk's terms says so. The same holds for the rows of `hub.packs`.
- Opening a pack that is free for research alone says so in one line on the log, once a session for each dataset, with where a licence for other use is had. `DMIPY_REPLAY_TERMS=quiet` leaves it out.
- `repr` of a pack shows its size, its shape and its terms.

### Fixed

- A reading of stored columns that lasts longer than about an hour no longer ends with `PrivateOrMissing`: the address a file's ranges are
  fetched from expires, and the Hub is asked for a new one. A file the Hub itself refuses is still refused at once.
- A file that broke off on the way was kept in the cache as whole where the Hub states no sha256 for it. Its length is checked now, and it is begun again.
- A busy Hub and a broken connection no longer end a read. HTTP 429, 500, 502, 503 and 504 and a connection that breaks are tried again, six times in all; the wait is what the answer states (`Retry-After`, or the Hub's `RateLimit`), at most two minutes, else 2, 4, 8 ... seconds. All requests to one host wait together, one line in the log says so, and the refusal at the end (`HubBusy`) names `HF_TOKEN`.
- The binding read no longer binds water that has met no wall yet. The stored contact of such water wavers by its rounding, and the reader kept the rises and lost the dips. In slow water, with contact in few bits, the total magnetisation came out up to 0.013 too low early in a pulse train; now 0.0015 at most. Water that touches at once, and bound starts, were right.
- `replay_bloch` places the walkers in the stated voxel when a pulse of finite length plays under a gradient, also where that gradient balances at the readout. Such a pulse selects a slice; every walker stood in its middle, so a slice of 5 mm in a voxel of 20 mm came back whole, 1.00 for 0.25, without a word. It needs a prescription with a voxel size; without one the read is as before, and says so by name (`slice_read_at_its_middle`), unless the sequence states `voxel_scale="substrate"`.
- `replay_bloch_jax` finishes compiling when one piece of the walk holds many turns of a finite pulse, as the first piece does when the pulse began before the window being read. The turns were written out one after another; 16 of them took two minutes to compile and 30 had no end. More than four are now taken in an inner loop (30 compile in 2 s, within single precision of `replay_bloch`); four or fewer are played as before, bit for bit.
- `replay_bloch` reads each readout at its own instant. It read at the nearest end of a stored block, up to half a block early or late and without a word: a train of 40 pulses 28 ms apart, read 0.113 ms off, came back 0.6 per cent low (`exp(-0.113 ms / T2)` with T2 = 19.8 ms). The piece of the walk a readout falls in is now cut at the readout, and the state there is read. A readout on a block's end reads as before. `echo_times` is the same statement for the propagators `replay_bloch` and `replay_bloch_jax` (`echo_steps` stays the block-index form).
- `replay_bloch` places the walkers in the voxel for a train of pulses whenever the gradient leaves a moment between two of its pulses, also when the lobes cancel at the readout. A steady-state train whose gradient changes sign from period to period came back as if the voxel were one point: 0.0150 for 0.0004 with 40 pulses of 60 degrees. Without a stated voxel size such a read is refused. A balanced train, a spin echo and a stimulated echo read as before.

### Upgrading from 0.3.5

If you replay saved packs, check composite RF pulses, echo times and the estimator before comparing saved signals.
Use dmipy-replay **0.4.x** with dmipy-sim **4.0**, dmipy-fit **4.0** and dmipy-design **4.0** when you use those tools.
The umbrella is dmipy **4.0**, with dmipy-tract **0.2** for optional tractography.
The released sim 3.0.2 and fit 3.1.0 require replay below 0.4. A script that only reads packs needs only the reader.
Read **What stops a script** first, then **Numbers that change without an error**. If you also
write packs, fit models or design acquisitions, read the corresponding companion's upgrade notes before regenerating inputs.

### What stops a script

- `flip_deg is required for a phase-varying composite pulse` (or `flip_deg is required for a phase-varying B1Pulse`) — declare the intended net flip, e.g. `flip_deg=180` for the composite inversion 90ₓ–180ᵧ–90ₓ.
- `rf_pulse_starts_before_sequence` — centre a finite pulse no earlier than half its length. For builder-generated excitation set `SequenceTiming(t_prep=...)` to at least half the excitation duration. For a hand-built sequence move the subsequent pulses, gradients and readout by the same amount, and cover the full grid with the walk.
- `echo_beyond_walk` — shorten the echo or extend the simulated trajectories to cover it. The error prints both times. Extra grid samples beyond a covered readout need no extra walk. This also applies to scalar per-trajectory reads and to `study`, including native Pulseq imports with a shifted clock.
- `multi_echo_read` — use `replay_bloch` for all echoes, or state the one readout the scalar route should use.
- `rf_pathway_sum` — a pulse splits the magnetisation, as every pulse of a steady-state train does, so the readout is not one phase per walker. Use `replay_bloch`, which plays every pulse. `replay` and the other phase reads returned a wrong number for such a train without a word.
- `rf_role_unknown` — state the pulse's role as its label: `RFEvent(t_s, flip_deg, "Mz→Mxy")` (or `"excite"`) for an excitation and for every pulse of a steady-state train, else `"refocus"`, `"store"`, `"recall"`, `"inversion"` or `"saturation"`. Without a label only 90 and 180 degrees are read. `replay_bloch` asks for the role when a gradient plays and the winding across the voxel is not declared: it follows from the roles, and a pulse with an unknown one left it out without a word.
- `TypeError: occupancy_at() missing 1 required keyword-only argument: 'event_clock_offset'` — supply the translation in seconds from stored event times to the acquisition clock, explicitly zero when they already share a clock. Upgrade dmipy-sim if its continuation code makes this call.
- `window_opening_missing` — use a pack whose `provenance.window` supplies the original clock's `index` or opening time `t0` in seconds.
- `window_clocks_mixed` — continue the original walk and cut the desired window afterwards. A continuation made from a cut starting partway through a walk mixes two event clocks.
- `the analytic pose response of … needs its angular band limit` — for a dispersed closed-form substrate, supply `angular_band(seq) -> (L, eps)`, where a spherical polynomial of degree `L` approximates the directional response to within `eps`. Use a supported dmipy-fit 4.0 model, a pack-backed orientation distribution, or evaluate individual point orientations directly.
- `angular_band returned (L, eps)` — declare a non-negative integer degree (scalar or per measurement) and a finite non-negative residual.
- `declares an angular band of …, past the 256 orders` or `the analytic pose response of … still has a tail at order …` — use a response with a valid bound within 256 orders, read point orientations, or use a simulated pack.
- `analytic_pose_response evaluates row subsets of the acquisition and needs …` — pass a sequence that supports measurement selection, or build and read its rows separately.
- `axial-orbit: …`, `full-orbit: …`, `odf: …` or `… needs the pose expansion` — remove the forced estimator to let replay choose, use `estimator="naive"` for a direct weighted mean, or let replay expand the requested distribution over poses.
- `unknown replay estimator` — use a documented estimator name, or let replay select it.
- `axial_diffusion: …` — remove forced `estimator="axial"` if geometry, Gaussian increments along the fibre, time steps, pool occupancy, gradients or field fail its checks.
- `phase_split: …`, `axial_read: …` or `full_read: …` on a spatially varying field — use direct replay. `phase_vectors` still refuses any active field term and still returns its original three values.
- `ScannerSequence.select` row out of range — pass measurement indices in `range(n_meas)`.
- `surface_promise_without_channel` — regenerate the pack with wall-contact data for positive surface relaxivity, or use a zero-relaxivity envelope when no wall contact is needed.
- `surface_flag_mismatch` — regenerate with an envelope whose surface-relaxivity flag agrees with its bound.
- `field_flag_mismatch` — regenerate with the envelope's field flag and the stored field channel in agreement.
- `channel_storage_mismatch` — re-export so that channels declared absent have no stored tensors. A header-only check can inspect declarations alone.
- `header_duplicate_key: <path>` — re-export with one occurrence of each JSON key, including equivalent escaped spellings.
- `voxel_finer_than_certified` — use one voxel containing the whole simulated cell when that's all the certificate covers, or use a pack certified for finer voxels.
- `per_pool_read_of_whole_cell` — read the pools together, or use a pack with a separate certificate for the requested pool.
- `columnar_block_digest_mismatch` or `columnar_padding_nonzero` — fetch a clean copy of the pack or re-export its damaged blocks.
- `columnar_column_block_absent`, `columnar_column_codec_unsupported`, `columnar_column_layout_unsupported` or `columnar_bands_mismatch` — fetch all blocks from the same commit, or re-export in a supported layout with matching time-mode counts.
- `host_dither_route`, `host_dither_record_unknown`, `host_dither_runs_invalid` or `host_coding_field_absent` — use a route that supports the pack's stored quantization offsets, or regenerate with valid offsets and coding fields.
- `header_column_wrong_version`, `header_column_inline`, `header_column_missing`, `header_column_descriptor`, `header_column_sha256_mismatch` or `header_column_payload` — reread a complete export at one commit with valid external header columns. Regenerate an invalid export.
- `design_mask_mismatch` or `design_table_mismatch` — regenerate the spin-weight column with the selection mask and design table from the same seeded design.
- `tissue_water_missing` — use the reuse read named in the message to include omitted water inside sealed axons or in myelin. The message includes the missing share when the header provides the areas.
- `reuse_rung_too_short` — choose a longer stored trajectory set for the scaled pore when the omitted echo contribution exceeds its error limit.
- `surface_window` — choose a longer stored trajectory set for the sheath, or end the active field and gradient before the scaled surface window ends.
- The address and `revision=` state different revisions, or `revision=` is supplied for a local path — give one Hub revision and remove the keyword for local opens. If the Hub returns another commit, reopen at the intended commit.
- `UnknownRevision`, `NoSuchFile` or `PrivateOrMissing` — check the commit or branch, the file path at that commit, or the dataset and your access token, respectively.
- Invalid Watson concentration, degree or axis — pass a finite non-negative concentration, a supported degree and a valid direction. Invalid `ensemble` inputs — pass floating-point values in the documented domain.

- `g_read_needs_permeability` — replay a direct walk at the intended g-ratio (inner-to-outer axon radius) and permeability.
- `g_limits_unmeasured`, `g_partial_exchange_start` or `g_pool_not_decoded` — use a direct read for exchanging water, partly sampled exchange pools or starts inside walls.
- `g_pool_total_needs_whole_cell` — use one voxel containing the whole cell for `pools=`, or omit `pools=` to read outside water by voxel.
- `g_pool_composition_incomplete` — walk the plain-axon water for a total, or omit `pools=` for outside water.

### Numbers that change without an error

An estimator turns simulated spin trajectories (walkers) into a signal estimate. A band is a stored time mode of a trajectory. Use the same pack and acquisition when checking the effect of this upgrade.

| What you do | Direction and size in an example | Why the new result is right | How to get the old value |
| --- | --- | --- | --- |
| Call `pack.replay` or `pack.study` on a pack with a declared symmetry | For a 2,000-trajectory, 32-band cylinder at b = 1,000 s/mm², diffusion alone across the axis rose **0.792086 → 0.800791** (+0.008704). With T2 of 50 and 80 ms it rose by 0.007682 and 0.008035. The same changes appeared at 3 and 7 T in a study without active susceptibility, and turning the cylinder swapped the affected directions. An independent 2,000-trajectory, 64-band cylinder at the same b-value, with square 1 ms gradient lobes 4 ms apart and TE = 6 ms fell **0.855060 → 0.852860** across the axis. | Averaging over symmetry-equivalent orientations preserves the expected signal and reduces Monte Carlo noise. The change can have either sign. An eligible straight-fibre pack can also integrate independent Gaussian diffusion along the fibre, changing the signal, standard error and plan. | Pass `estimator="naive"` to either call for the old weighted mean on the same pack and waveform with the same timing and read settings, provided the read is still admitted. |
| Compare a replay signal with a saved dmipy-fit 3.1 result | Five fit comparisons on stored test packs, including a complex read across two windows, differed by 0.00026–0.010 in absolute signal after changing the replay default. | Fit 3.1 used the direct weighted mean. The new reader can use symmetry averaging. | Compare with `estimator="naive"` on the same admissible read. For a supported fit-and-replay installation use fit 4.0 with replay 0.4. |
| Run a magnetic or diffusivity-adjusted `pack.study`, even with `estimator="naive"` | On a magnetic pack with B₀ along x, a signal fell **0.67326185 → 0.67244300** (new standard error 0.00449557). A tissue at D = 1.6 × 10⁻⁹ m²/s on a 2 × 10⁻⁹ m²/s walk can now be read without manually making a time-scaled view. | Each tissue, scanner and acquisition uses replay's field direction, field strength, field bands, tissue clock and eligibility checks. A batch can share a band count different from a read of one row. | The estimator option restores the mean only. For the old field or timing calculation there is no way back, keep 0.3.5. |
| Use finite T1 in `replay_bloch` with a later pulse that tips recovered magnetisation | At TE = 6 ms, T1 = 1 s and 90% B1 with the 90ₓ–180ᵧ–90ₓ composite refocusing pulse, the b = 0 magnitude fell **0.7406 → 0.7398**. The diffusion-weighted transverse cylinder read fell 0.592908 → 0.592225 and the axial read rose 0.020720 → 0.020730. With the 64-band cylinder above, T2 = 50 ms and zero offset, the b = 0 magnitude rose 0.884076 → 0.884118. At 225 Hz it rose 0.893079 → 0.893708. A static 20-pulse 60° train at 100 ms spacing (T1 = 1 s, T2 = 80 ms, read at 1.901 s) grew from about −1.98 × 10⁻⁷ i to −0.122654 i. | Longitudinal magnetisation recovers towards equilibrium in each pool, during and between pulses, with water fractions counted once. A later pulse can add recovered magnetisation to the echo or cancel part of it. This applies to imperfect spin echoes, stimulated echoes, recovery preparations and pulse trains in NumPy and JAX. | No way back, keep 0.3.5. Omitting T1 changes the physical model. |
| Read an analytic free-water voxel with `ReplayPhantom.replay_bloch` | With T1 = 1 s and T2 = 50 ms, a stimulated echo (90° pulses at 0, 5 and 25 ms, read at 30 ms, no field) moved **−0.5379 → −0.7846**. A spin echo (3 ms pulses starting at 0 and 10 ms, read at 21.5 ms) moved **0.651 → 0.671 − 0.002i** at zero offset and **0.651 → 0.507 − 0.036i** at 50 Hz. A gradient echo (2 ms 30° pulse, read at 12 ms, 50 Hz) moved **0.393 → −0.375 − 0.124i**. A short-pulse spin echo stayed within 0.004. | RF, field, T1 and T2 act together through the sequence, as they do for a packed substrate. The scalar `ReplayPhantom.replay` calculation is unchanged by this fix. | No way back, keep 0.3.5. |
| Read during a pulse with a carrier offset | Two 60° pulses at 500 and 1,000 Hz, starting at 0.20 and 2.60 ms and lasting 1.50 and 0.76 ms, changed **0.10 − 0.64i → −0.26 + 0.61i** at the 3.14 ms readout (113 Hz uniform offset, T1 = 90 ms, T2 = 25 ms). | The signal is expressed in the scanner's rotating frame at every readout, including during an offset pulse. | No legacy read option, keep 0.3.5 for the previous output. |
| End the propagated sequence inside a finite pulse | The echo agrees with a longer propagation read at the same instant. The change depends on how much of the pulse extended beyond the endpoint. | Only rotations played before the endpoint contribute. The remainder is no longer compressed into the last time step. A pulse beginning after the interval is refused with `RF event at t = … lies outside the walk`. | No way back, keep 0.3.5. |
| Construct a `B1Pulse.windowed_sinc` | On a 1 ms Hamming-windowed pulse sampled at 1 µs, a 90° request with two or three zero crossings per side gave **79.1° or 68.9° → 90°**. A 180° request gave **158.3° or 137.8° → 180°**. A 700° request with three crossings gave **535.94° → 700°**. | Signed RF area determines the flip of a fixed-phase pulse. Negative side lobes undo some rotation. Check peak B1 against scanner limits with the corrected calibration. | Remove any manual compensation when targeting the desired flip. To retain an old played pulse, reuse its saved samples and declare the signed-area flip. |
| Compare TE or relaxation with preparation | For a 3 ms excitation, centre it at least 1.5 ms after sequence start. In FEXI, reported TE and transverse time each decrease by the nonzero preparation interval, with the existing pulse, gradient, mixing and readout placement. A scalar T1 read no longer attenuates during idle time before excitation. | TE starts at excitation. The builder translates the played grid and readout with any specified preparation, and the walk covers them from sequence start. | Use the full grid or readout timestamp for time measured from sequence start. For the previous relaxation calculation, keep 0.3.5. |
| Read an echo on a grid that extends past it | With TE = 5 ms, a 7 ms grid and T2 = 31 ms, the signal rose **0.7978725137 → 0.8510449577**. | Relaxation, wall contact, gradient phase and field phase stop at the stated readout. | To reproduce relaxation through the tail, state the grid end as the readout if that is the intended measurement. For the original acquisition and previous calculation, keep 0.3.5. |
| Put a hard 90° pulse at the readout at the end of the walk | The complex signal changed **0 → −i** for a spin initially at equilibrium. | The endpoint read includes the pulse at that instant. | No way back for that schedule, keep 0.3.5. |
| Import native Pulseq RF without a preserved dmipy grid or RF schedule | At a 20 µs sample interval, a file with a zero-offset 0.8 ms inversion before excitation moved the readout from **4.96 to 7.20 ms**. In checked block-pulse examples the old signal was up to 0.7% too high, with a larger difference when a gradient moment remained at the echo. The b-value can change in that case. | The sequence clock starts at the onset of the first pulse at any carrier offset. The diffusion-encoding gate still starts at the excitation centre. | Recheck the readout and walk length after re-import. For the old import calculation, keep 0.3.5 or use the saved acquisition if it still gives the intended read. |
| Read a later window alone with event-stored pool occupancy and relaxation | A standalone later-window read that returned **1** returned approximately **0.56** with relaxation. The whole pack and first window already applied it. | The reader aligns events on the original walk clock before applying T1 and T2 in the requested window. | No way back for that relaxing read, keep 0.3.5. |
| Project a dispersed closed-form substrate over orientations | Coefficients and error bounds can change with the declared degree and residual. For isotropic `FreeWater`, the angular degree and residual are both zero. | The projection resolves the declared orders and includes the residual in the error bound. Sampling a finite set of directions cannot bound response between the samples. | No legacy projection option, keep 0.3.5. |
| Evaluate Watson orientation distributions or equal-concentration Bingham distributions | At concentration 700 and harmonic order 16, the former asymptotic approximation erred by about 0.004. The evaluation uses a positive-term series up to concentration 10¹⁰, where the leading asymptote is below 10⁻¹³ through order 64. | The series avoids cancellation at high concentration and supplies the same stable ratios to the equal-concentration Bingham case. | No way back, keep 0.3.5. |
| Read concomitant phase or position records after `ScannerSequence.select` | A result now uses the selected measurement's own phase and position entries, including arrays and flattened phase records. The difference depends on the rows selected. | All row-indexed records used by the accessors follow the selection. | To use another record, supply it explicitly. For the old selection behavior, keep 0.3.5. |
| Dispatch on the family returned by `from_pgste_waveform` | The family string changes from `pgste` to `waveform`. The stimulated-echo structure, mixing time and flip angles are retained. | An arbitrary designed gradient need not satisfy the canonical PGSTE assumptions used by closed-form models. | Use `pgste(...)` for a canonical PGSTE. For the legacy family string on arbitrary input, keep 0.3.5. |
| Read the complex signal, or the phase, of a spin echo with a static field (`pgse`, `ogse`, `dde`, `tde`, `mde`, `splice`, `cpmg`, `from_btensor_waveform`) on a grid of an odd number of steps, which the default `n_t=1000` is (999 steps) | The echo kept the phase of one step of the field: `gamma dB0 TE / 999` is 0.013, 0.027 and 0.061 rad at TE 30, 60 and 135 ms for 0.24 ppm at 7 T. It is now zero. A magnitude moves much less, and only when the field differs between pools; a read without a field does not move, and neither does a grid with an even number of steps. | The 180 at TE/2 lay in the middle of a step and was played at the next sample, so the field acted over one step more before the pulse than after it. The step that holds the pulse now counts its time on each side. | Compute the read again (complex signal, phase, a fit that uses the phase). Grids with an even number of steps were right and do not move: `n_t` odd for `pgse` and `ogse` (1001 was always right), `n_t_per_echo` even for `cpmg` and `splice` (the default), an even TE in steps for `dde`, `tde` and `mde`. |
| Read a refocusing train (`cpmg`, `splice`, `constant_gradient`) with a microscopic static field (a field pack, or a field that differs between pools) through its pathways (`train_response`, `closed_form_train`) | The signal moves slightly on some grids, the default among them. In the worst train tried, a pathway kept 1.0 ms of the field too much: 0.63 rad for a field difference of 100 Hz. A uniform offset, and a train without a field, do not move beyond one step of relaxation or stored time. | Where a pulse lies on a sample, rounding could leave that sample in the interval before the pulse, so the pathway counted one step too long on that side. Each interval now holds exactly its own samples. | Compute the read again. |

### Added

- Inspect `result.estimator`, `result.se` and `result.cutoff_error` to see the calculation, sampling standard error and estimated signal contribution of omitted time modes. A mixed acquisition reports per-measurement estimators and plans, grouped by sequence in a `Protocol`. A `study` reports standard errors per tissue, scanner and measurement, with NaN where replay supplies none. Use an individual Bloch replay with explicit bound-pool parameters for a relaxing bound pool. Use `tol=None` without count limits to read all stored modes. The error estimate assumes independent omitted contributions and uses half their projected phase variance. One restricted-cylinder read exceeded it by roughly a tenth.
- Use the automatic symmetry estimate on balanced, collinear gradient rows when weights are constant within each selected pool and its field is off or uniform. Collinearity respects the waveform's numeric precision. A boolean trajectory mask or position-dependent weights use the direct mean, with the reason in `result.plan.estimator_note`. Orientation distributions can use an expansion over poses.
- Inspect field eligibility with `field_scopes` and `field_term_active`. The verified case with a uniform induced field is the interior of a single isolated hollow cylinder, with an impermeable, non-binding wall and only the sheath magnetic. Periodic copies, combined sources and incomplete declarations are treated as varying fields. In one short spin echo the default plan dropped all 16 field modes, while a full read kept a 0.00633306 rad residual and was refused on the varying field. A PGSE with 0.5 ms pulses 4 ms apart, b = 10⁵ s/m², 3 T and susceptibility −10⁻⁶ retained 9 of 128 modes and 0.29 rad peak residual and was refused.
- Use `phase_split` for gradient phase vectors plus per-trajectory field phase where the field scope allows it. Use `axial_orbit` for a cylinder and `full_orbit` for a sphere to average over equivalent gradient directions, or `axial_read` and `full_read` for averages with a standard error and optional empirical Bernstein bound. The bound requires equal effective weights over selected trajectories. The symmetry axis follows the read frame, and the declared symmetry must hold for the geometries the trajectories reach.
- Use `odf_read` and a `FOD` for a Watson, Bingham, measured or isotropic orientation distribution. `FOD.bingham(frame, kappa, lmax)` constructs a Bingham distribution. The spherical harmonic calculation selects the smallest even order meeting `trunc_tol` and reports the bounds, chosen order, per-trajectory signals, standard error and optional empirical Bernstein bound. Pass a `FOD` rather than raw coefficients.
- Select the recorded echoes on a refocusing schedule. Replay and planning use the encoding, relaxation and field history up to a single selected echo. Use vector Bloch replay for multiple readouts. Only rephasings reached before the next pulse qualify.
- Build double or triple diffusion encoding with `dde` or `tde`, and four or more pairs with `mde` (which also accepts two or three). Each pair can have its own direction and timing. Mixing intervals separate pairs, and the b-tensor sums the paired contributions. Use `slew_rate=` for trapezoidal ramps, `timing=` for a `SequenceTiming` budget and `TE=` on the sample grid. For `tde` or `mde` inspect `build_record.pair_starts_s` and `b_per_pair` for the played starts and sample-integrated b-values, including ramps.
- Build a constant-gradient spin echo or Carr–Purcell train with `constant_gradient(G, T, n_echoes=...)`. Specify gradient strength in T/m and total time in seconds. Use `refocus=False, allow_unrefocused=True` for the free-induction decay. The free-diffusion signal at a fixed total time has an attenuation exponent proportional to `G² T³ / n_echoes²` for the refocused train.
- Build balanced steady-state free precession with `bssfp(TR, flip_deg, n_dummy=...)`. Specify enough dummy pulses to reach the intended steady state. Read its T1, T2 and off-resonance response with `acquisition.epg.bssfp_signal`, which sums the coherence pathways. `pathway_weight` refuses this new family because it has no single pathway.
- Build multi-echo GRE with `mgre`, inversion or spoiled saturation recovery with `inversion_recovery` or `saturation_recovery`, and variable-flip spoiled GRE with `vfa_spgr`. Use `B1Pulse.gaussian` for a sampled Gaussian preparation or `ogse(..., shape="sine")` for a sine gradient on a compatible sample grid. Inspect `total_nutation_rad` or `total_nutation_deg` for the integrated RF rotation rate.
- Pin a Hub pack with `hf://owner/name@REVISION/path` or an explicit `revision=`. A slash in a branch name is percent-encoded. All reads for an open resolve to one commit. Use `pack.pinned.uri` or `hub.packs` to record a reproducible address. A cached full commit can reopen without network access. `read_rpk` also accepts Hub addresses.
- Read additional columnar layouts with stored origins, linked channels, quantization offsets, external header columns or verified seeded spin-weight designs. Reuse simulated motion inside sealed pores and myelin sheaths via the documented `reuse` and `surface_read` routes. Their feature and codec checks report incompatible records by name. See `columnar_origins`, `dither`, `weighted_field`, `g_pools`, `g_menu`, `reuse` and `surface_read` for their route-specific refusals.
- Read a g-ratio menu for impermeable walls and starts outside. It reports the water and starting pools for each allowed read. With `pools=`, a total needs one voxel containing the whole walked cell and all its water represented. A total including unwalked plain axons is refused. Read outside water without `pools=`.

### Fixed

- A read without a stated tolerance now reads every stored band and mode (`tol=None`), in `replay`, `replay_weighted`, `replay_weighted_voxels`, `walker_signals`, `walker_phases`, `walker_primitives`, `plan`, `field_term_active`, `RemotePack` and `PartitionPhantom.replay_weighted`. Before, the default was `tol=0.25`: the plan kept the fewest bands whose estimated error was a quarter of the pack's Monte-Carlo floor. For a strong gradient that read is as good as the full one, but for a weak gradient (b below about 0.1 ms/µm²) the walkers' signals hardly differ, so the floor is no measure of how precise the read is, and the plan can keep no band at all or only two. Leaving bands out changes the signal, and for a weak read the change is a bias of the read, not noise. On a pack of 122,880 walkers at b = 0.04 ms/µm² the signal was 0.0001 to 0.0007 too high, a diffusivity 0.3 to 1.1 % too low; on the test pack `windows.rpk` a PGSE of 10 ms pulses 100 ms apart at b = 0.1 ms/µm² kept no band and read 0.99915 where every band reads 0.99989. The plan's own stated error (`cutoff_error`) was a model and could be smaller than the true one. The default was 0.25 in every release that has the planned read, 0.3.5 included. Anyone who read weak gradients or fitted a diffusivity from a default read is affected; a read that states `tol=` (0.25 included) is unchanged, bit for bit, and `PLAN_TOL` (0.25) is still the number to pass for a cheaper read. A read that states `K=` or `modes=` without `tol=` now reads the other kind in full, where it used to plan it at 0.25. A default read now decodes every stored band, so it takes more bytes and time than before, most for a strong gradient on a pack with many bands; pass `tol=0.25` for the old read where that is acceptable.
- A refocusing pulse between two samples of the grid is placed exactly. A spin echo on a grid of an odd number of steps (the default `n_t=1000` of `pgse` and `ogse`; `cpmg` and `splice` with an odd `n_t_per_echo`; `dde`, `tde` and `mde` with an odd TE in steps) played its 180 at the next sample, so a static field was refocused to within one step and the echo kept that step's phase. `RFSchedule.step_sign` is the one rule, used by every builder and reader of the effective gate: the step that holds a refocusing pulse is counted with its time on each side (`0` for a pulse in the middle), so the gate's integral is exact for any number of samples and no array length, gradient, b-value or echo time changes. The pathway gates of `replay.pathways` and `from_btensor_waveform` (a default 180 at exactly TE/2) follow it. `cpmg` with an odd `n_t_per_echo` and `alternate` polarity is no longer refused as unrefocused. A train's pathway gates start each interval at the pulse's own sample, also where the sample's time is rounded to just below the pulse's; before, that sample could keep the sign, or the storage, of the interval before. A Pulseq file whose 180 lies between samples reads with the step shared: its `G_eff` at that step, and so its b-value where a gradient is on there, change by the share (an OGSE file of the tests by 0.2 %).
- A pack whose certificate states the accuracy of the whole pack only is still refused by default, but the refusal now says so,
  with the stated errors, and names `allow_uncertified=True`, which opens it. Before, it said that the pack states no accuracy.
  A pack in an older format, which no option opens, is refused for its format first.
- Read `dmipy_replay.__version__` to get the installed distribution version. An uninstalled source tree reports `"unknown"` when there is no distribution metadata.
- Select trajectories, voxels or byte ranges from a columnar field view and retain the exact values stored for weighted field data, using the same decoding as an opened pack.
- Follow a Hub redirect or reuse a cached download address without forwarding the Hub token to another host.
- Read a lumen (the inside of a hollow fibre) with `reuse.read_lumens` when the error bound for the unwalked tail fits the selected trajectory set's limit. The `ObjectRead.dropped` bound includes omitted gradient and field phase and wall-contact uncertainty. The read completes bulk and surface relaxation over the full interval. Pool and voxel composition carry the bound forward.
- Call `orbit.axial_orbit` with NumPy alone. Its J₀ evaluation agrees to 10⁻¹⁴ through argument 10,000. In a 100,000-trajectory, 64-direction comparison the axial read took about 1.5 times the direct mean. A study with 24 tissues, 50,000 trajectories and 64 directions took about three times the old study time.
- Rebuild a `dde` or `tde` sequence with `instantaneous()` while retaining the requested slew rate, timing budget and TE.
- `from_btensor_waveform` still refuses a waveform whose played gradient is not refocused at the echo, but when its
  default 180 falls between two samples (TE/2 not a whole number of steps) the refusal now says where the default pulse
  fell, in steps, and names the `echo_idx` that plays it on a sample. A stated `echo_idx`, a default pulse that falls on
  a sample, and every other builder's refusal keep the shared message.

### Internal

- Share the spherical Bessel recurrence across NumPy, JAX and PyTorch.
- Assemble PGSE, DDE, TDE, MDE and OGSE with shared pair timing and validation. Identity tests cover pre-existing builder outputs, allowing the sign bit of zero gradient samples for DDE and TDE.
- Require distinct supported OpenBLAS comparisons in the full decoding test selection and avoid a forced Haswell kernel that crashed on some AMD hosts.
- Keep orientation-averaging measurement tools and regression checks for sequence assembly, steady gradients, steady state and dispersed orientation calculations.
- Parse pack headers and metadata through one duplicate-key-checking reader.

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
