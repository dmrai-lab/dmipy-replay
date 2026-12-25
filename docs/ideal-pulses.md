# Idealised pulses: reading stored instants and stretches

A pack whose reads are all idealised stores a few numbers per walker instead of a fine
path: one column, three numbers per entry and walker, in the substrate frame, unwrapped.
Both kinds of entry share **one reference — the walker's position at a named anchor time**.
The anchor is an instant entry in the list whose row is zero (no stream, no bytes per
walker); the start position is stored once, as `start_position` names.

- an **instant** entry stores the displacement from the anchor at one time, in metres;
- a **stretch** entry stores the integral of that displacement over the time between two
  edges, in metre seconds, summed along the path as walked.

Each entry's numbers are whole numbers of its stated `number_step` at its `bits` depth,
stochastically rounded in the walk and losslessly coded per entry with the bitshuffle-zlib
codec (`stream` and `chunks`, the codec the record names). The descriptor records the largest
rounding and the phase error at the largest q or G, the walk's step, the water's label
column, and the largest q and G it holds for. Times are exact (rational or decimal text)
and compared exactly: an instant or edge that is not stored is refused, naming the nearest
stored one — never interpolated, never read from bands. Everything read this way carries the
record's `notice`: *Idealised pulses, not playable on a scanner*. Surface relaxation and a
magnetic field are refused by name; the columns `local_time_instants` and `field_instants`
are reserved for them.

The column is the default; a pack may store the ordinary position bands **beside** it — the
record's `band_hz` and `bands_per_window` name them, and the pack carries its ordinary window
table and band tensors. An idealised sequence is still read from the column, never from the
bands; a finite gradient — a scanner's sequence — is read from the bands exactly as in the
same pack without the column, with the ordinary route's own limits, and the result's plan
names the source that answered (`position_source`: `"position_integrals"` for the column,
`"bands"` for the stored bands). The start position is the array `start_position` names;
when that name stores no array and the pack carries bands, it is the first band window's
start — the position coefficients' first exact endpoint, read with no band decoded.

The examples below use a pack `pack` that carries the column (see
`tests/data/ideal_pulses/` for small packs in this form, and the writer's own
example pack beside them).

## Signal

A sequence of pulses without width, each at a stored instant, whose moments sum to zero:

```python
wave = {
    "pulse_shape": "ideal",
    "notice": "Idealised pulses, not playable on a scanner",  # the pack's own notice
    "echo_s": 0.1,
    "pulses": [
        {"time_s": "3/100", "moment_rad_per_m": [5e4, 0.0, 0.0]},
        {"time_s": "7/100", "moment_rad_per_m": [-5e4, 0.0, 0.0]},
    ],
}
S = pack.replay(wave)                     # magnitude; complex_signal=True keeps the phase
S.plan["position_source"]                 # "position_integrals"
S.se                                     # one complex-signal standard error
```

Any number of pulses may stand in one sequence while their moments sum to zero. A
sequence whose moments do not sum to zero also needs the absolute anchor position, so it
requires the start instant (time zero) among the entries and the stored start position;
without either it is refused by name. A finite lobe reads the stretches its interval
covers instead: declare `"pulse_shape": "square"` with `intervals_s` and
`gradients_t_per_m`, and the two kinds may stand in one dict. On free water the pair
above answers `exp(-b D)` with `b = q² Δt`.

Pass a list of waveform dicts to read a curve. The signal and `S.se` have one entry
per dict, in input order, and `S.plan` holds the corresponding plans. The standard
error combines variation in the real and imaginary signals, even for a magnitude read.
It uses the same walker weights and pool selection as the signal. Select a pool by
its name or id with `compartment`. An unknown pool reports the available pools.

## Plan one walk

`walk_needs` takes the waveforms you would replay. `ideal_pgse` builds an instantaneous
pair from its separation and b-value in s/m². `square_pgse` builds two finite-width square
lobes from their width, onset separation, gradient strength in T/m and echo time.
Their outputs can be passed directly to `pack.replay`.

    >>> from dmipy_replay import ideal_pgse, walk_needs
    >>> first = ideal_pgse((1, 0, 0), 0.02, bvalue=1e8)
    >>> second = ideal_pgse((0, 1, 0), 0.03, bvalue=1e8)
    >>> needs = walk_needs([first, second])
    >>> str(needs.length_s), tuple(map(str, needs.cut_points.instants_s))
    ('3/100', ('0', '1/50', '3/100'))
    >>> str(needs.cut_points.common_interval_s)
    '1/100'

The plan includes a zero-time anchor, each distinct pulse instant and each distinct lobe
edge. Adjacent edges delimit the stretches to store. The common interval is the largest
tick that reaches every cut point and the end of the walk exactly. If it is too small
for your simulation, regroup the waveforms and plan each group separately. Float times
for idealised pulses must be within two floating-point spacings of a picosecond tick.
Use decimal or rational text or a `Fraction` for explicitly finer clocks.

Played sequences report the largest gradient and slew on any axis, or the shared
`ScannerSequence.scanner` name when every sequence declares it. Plan played and
idealised acquisitions in separate calls.

For equivalent reads on a reference diameter at the same diffusivity, call
`scaled_sequences(sequences, diameters_m, reference_diameter_m)`. It returns one tuple
of waveforms per diameter in input order. Pass `itertools.chain.from_iterable(scaled)`
to `walk_needs` for a single reference walk. For a diameter ratio `d/r`, the clock changes
by `(r/d)²`, the gradient by `(d/r)³` and an instantaneous pulse's moment by `d/r`.

This is right for diffusion between sealed walls only. T1, T2, a surface relaxivity, a
permeability and a susceptibility do not follow the changed clock. With any of them, read
the pack at the other size, `pack.at_length_scale(d / r).at_diffusivity(D)`, and play the
sequence unchanged. That view has `r/d` times the walked
permeability; another permeability needs its own walk.

## Displacements

The displacement of every walker between any two stored instants, for the propagator or any other statistic of it:

```python
d = pack.displacements("3/100", "7/100")                 # (n_walkers, 3) metres, the pack's own frame
d = pack.displacements("3/100", "7/100", compartment=0)  # the walkers of one water
d.plan["dt_s"], d.plan["n_walkers"]
```

Weigh the rows by `pack.spin_weights` where a pack weighs its walkers unequally.

## D(t)

The mean squared displacement between any two stored instants, per walker differenced
before averaging, with a standard error that counts each walker once:

```python
m = pack.displacement_moments("3/100", "7/100")            # all water, averaged over the axes
m["msd"], m["msd_se"]                                    # mean squared displacement and its error
m["D"], m["D_se"]                                        # D(t) = msd / (2 Δt)
m = pack.displacement_moments("3/100", "7/100", direction=[1, 1, 1])   # along one direction
m = pack.displacement_moments("3/100", "7/100", compartment=0)          # one water
```

Any stored instant may serve as either end, the anchor included (its row is zero). On free
water `D(t)` answers the walk's diffusivity at every separation.

## K(t)

The kurtosis of the same per-walker difference, `K = <d⁴> / <d²>² - 3`:

```python
m = pack.displacement_moments("1/20", "9/100")
m["K"], m["K_se"]
```

K is a ratio, so its error is formed by the delta method on the ratio of means, from each
walker's influence value `(d⁴ - <d⁴>)/<d²>² - 2<d⁴>(d² - <d²>)/<d²>³` — the walkers at the
two times are never treated as independent. On free water K answers 0; in a sphere at long
times it answers -3/7.

## Water outside packed objects

A pack may declare water outside packed objects — the record's `exterior_pools` lists the
pool ids — and then states the exterior's step error in its fidelity block as
`exterior_step_error`, a number or `"unmeasured"` (the same block where a pack states its
step record). A pack that declares such water without the statement is refused by name.
Every read whose walkers include the declared water carries the statement in its result —
the moments dictionary and the signal's plan — and a read of the inside alone carries
nothing. A pack that declares no exterior water carries nothing either.

## Turning and placing the pack

`orientation` turns pulses without width and finite lobes alike: both are taken into the pack's own frame before the
phase is formed. A phantom that places the pack passes its pose the same way, and bins the walkers by the stored
start positions; a pack that stores none is refused by name (`position_integrals_start_missing`).
`displacements` are in the pack's own frame, and `displacement_moments` takes its `direction` there.
A distribution of orientations is refused by name (`position_integral_orientation`): read it pose by pose.

Every signal states `plan["rounding_phase_max"]`, the largest phase error in radians the stored rounding can give one walker
in that read: the entries used, each with its own rounding times `|q|` or `gamma |G|`. The header's `rounding_signal_bound`
holds while each stored time is used once.

## The views carry the column

`pack.at_length_scale(s)` scales the displacements by `s` (diffusivity by `s²`);
`pack.at_diffusivity(D)` moves every edge and instant to `t D / D'` — the moved times are
stated exactly in the view's descriptor, and a time outside the moved set is refused with
the nearest moved one (`pack.instants` and `pack.stretches` give the exact times as text, ready to state in a
sequence); `pack.prefix(t)` drops the entries past `t` (a cut before the
anchor is refused by name); `pack.walkers(a, b)` slices the column's rows, re-coded on the
same lattice. The stored streams stay byte-identical through every view; the similarity is
applied when a phase or a moment is formed. On a pack that stores bands beside the column
each view moves both halves together — the record beside the ordinary arrays, the walker
slice cutting both on the same rows — and `prefix` refuses by name, with the reason, a cut
that would shorten the walk: the reader never cuts or re-describes stored bands, and a
shorter duration is read from the pack as it is, with an echo within the walk.
