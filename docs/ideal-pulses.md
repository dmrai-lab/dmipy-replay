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
record's `notice`: *Idealised pulses, not playable on a scanner*. A magnetic field is refused
by name; the column `field_instants` is reserved for it.

**A wall that takes signal.** Where the pack also stores its contact as a running sum
(`contact_sum`) at listed instants, `replay(..., tissue=Tissue(rho2=...))` weighs each molecule
by `exp(-rho l / D)`, its contact from the start of the walk to the echo, on both sides of a
pulse. The echo must be one of the stored instants, or the read is refused and names the nearest:
contact is never interpolated here. Of a tissue only `rho2` and `D` are read. The reserved
column `local_time_instants` is not used.

**A pack without the column.** An ordinary pack of bands keeps three things of a molecule exactly:
where a stored window starts, how far the molecule has moved at its end, and how much contact it
has met. So pulses without width may stand at the start of the walk and at the ends of its
windows; any other instant is refused and the nearest is named. No band is read, so the limits of
the bands, in hertz and for the wall, do not bear on such a read; `contact_error` states what the
walk's own step may cost it at the wall. A pore of radius `a` walked for `t` gives the echo at
`D t / a^2`; `at_length_scale` gives others.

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
sequence unchanged. For plain replay of water that can reach a leaking wall,
the reference walk's drawable permeability must match the value in its file.
On this similarity view that permeability is scaled by `r/d`. Choose a target
with `replay_weighted` on a compatible reference pack for other permeabilities.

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

## D(t) and K(t) from the stored bands

A pack that stores no column of exact positions, or not the instants asked for, answers `displacement_moments` from its
position bands (`m["source"] == "bands"`; where the column holds both instants it is read as it is, adds no term and says
`"column"`). Times are seconds from the start of the window, exact text or numbers, and any two inside the window serve:

```python
m = pack.displacement_moments("0", "1/100", direction=[1, 0, 0])
m["msd"], m["msd_se"], m["D"], m["K"], m["K_se"], m["K_model_error"]   # K_se is the scatter of the walkers alone
m["added_msd"], m["added_share"]       # the term the bands above K add, in m^2, and its share of the msd
m["per_direction"]                     # per direction: a, a_fit, a_fit_se, a_wall, a_gap, a_source, a_over_sqrt_k
```

The position read from `K` bands lacks the bands above them, so `<dx^2>` is low (a few per cent at 1 ms and a fifth at 0.2 ms in
pores of 5 to 20 um, about a quarter in a 2 um cylinder). Band `k` has the variance `L_k 2 D T^2 / (k pi)^2`; free water has
`L = 1` and a wall lowers it by `a / sqrt(k)`. `a` is read two ways: from the wall where the spec declares it, `a = (S / n V)
sqrt(D T / 2 pi)` with `S / n V` equal to `1 / R` for a direction across a cylinder (scaled by the share of the direction across
the axis) and for a sphere; and fitted on the stored bands `K/2 .. K` after the rounding of the stored numbers (`s^2 / 12`)
is taken out. The wall's `a` is used where there is one and the fit is the check (`a_gap`); elsewhere (no spec, the pool outside
its wall, several instances, a permeable wall, a plane, whose side the spec does not state) the fit is used. The variance of
the bands above `K` is added to the difference of the two positions as an independent Gaussian term `v`: `<dx^2>` gains `v`
and `<dx^4>` gains `6 <dx^2> v + 3 v^2`. That term adds nothing to the fourth cumulant, and near a wall the missing bands are
neither Gaussian nor independent: K with the term is too weak, K of the stored part alone too strong. The read answers their
middle, and `K_model_error` is half their distance. It is zero where both times are stored exactly. The error of a difference between two times counts each walker once, as for the column.

Measured against the closed forms on walks made small (4000 walkers, reflecting walls, 64 stored bands cut to 16, 32 and 64):
the mean squared displacement with the term is within three standard errors at every time from 0.025 to 0.75 of the window for the
sphere (factor 3), the cylinder across (factor 2) and the slab (planes, factor 1), where the bands alone are 4 to 30 standard errors
low early on. For a sphere 5 um wide (40 000 walkers, the term 5.7 % of `<dx^2>`) K with the term is -0.400 and without it
-0.450, where the long-time value is -3/7 = -0.429: the read answers -0.425 with a `K_model_error` of 0.025.

Refusals by name: `band_moments_wall_near` where `a / sqrt(K)` (the wall's or the fitted, the larger) is above `max_a_over_sqrt_k`
(0.3: it costs up to 1.3 % of `<dx^2>` from 1 ms there, and at 0.54 the read is up to 3 % low from 1 ms on and up to 10 % off
before); `band_moments_kurtosis_term` where the term is above 6 % of `<dx^2>` (ask `kurtosis=False` for D(t) alone: `K`,
`K_se` and `K_model_error` are then `None`); `band_moments_compartment` (the walkers read must hold one pool), `band_moments_windows` (one window),
`band_moments_bands` (at least 8 bands), `band_moments_time`, `band_moments_axes`, `band_moments_diffusivity`.

A pack whose walkers weigh unequally (`spin_weights`) is read with the weights, on both routes: weighted means, the errors by
the weighted walker estimate (the residual of the ratio on each walker), and a walker of weight zero does not count. Walkers
that weigh alike read as the plain means and counts.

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
