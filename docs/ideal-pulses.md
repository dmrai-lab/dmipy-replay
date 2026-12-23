# Idealised pulses: reading stored instants and stretches

A pack whose reads are all idealised stores a few numbers per walker instead of a fine
path: one column, three numbers per entry and walker, in the substrate frame. Both kinds
of entry share **one reference — the walker's position at a named anchor time**. The anchor
is an entry in the list (the zero row) and costs no bytes per walker.

- an **instant** entry stores the displacement from the anchor at one time;
- a **stretch** entry stores the integral of that displacement over the time between two
  edges, summed along the path as walked.

Entries are whole numbers of a stated step at the depth they need; the descriptor records
the step, the depth, the largest rounding, the walk's step, the water's label column, and
the largest q and G it holds for. Times are exact and compared exactly: an instant or edge
that is not stored is refused, naming the nearest stored one — never interpolated, never
read from bands. Everything read this way carries the notice *not playable on a scanner*.
Surface relaxation and a magnetic field are refused by name; the columns
`local_time_instants` and `field_instants` are reserved for them.

The examples below use a pack `pack` that carries the column (see
`tests/data/ideal_pulses/` for small packs in this form).

## Signal

A sequence of pulses without width, each at a stored instant, whose moments sum to zero:

```python
wave = {
    "pulse_shape": "ideal",
    "sequence_notice": "idealised pulses, not playable on a scanner",  # the pack's own notice
    "echo_s": 0.1,
    "pulses": [
        {"time_s": "0.03", "moment_rad_per_m": [5e4, 0.0, 0.0]},
        {"time_s": "0.08", "moment_rad_per_m": [-5e4, 0.0, 0.0]},
    ],
}
S = pack.replay(wave)                     # magnitude; complex_signal=True keeps the phase
S.plan["position_source"]                 # "position_integrals"
```

A finite lobe reads the stretches its interval covers instead: declare `"pulse_shape":
"square"` with `intervals_s` and `gradients_t_per_m` (balanced at the echo), and the two
kinds may stand in one dict. On free water the pair above answers `exp(-b D)` with
`b = q² Δt`.

## D(t)

The mean squared displacement between any two stored instants, per walker differenced
before averaging, with a standard error that counts each walker once:

```python
m = pack.displacement_moments("0.03", "0.08")            # all water, averaged over the axes
m["msd"], m["msd_se"]                                    # mean squared displacement and its error
m["D"], m["D_se"]                                        # D(t) = msd / (2 Δt)
m = pack.displacement_moments("0.03", "0.08", direction=[1, 1, 1])   # along one direction
m = pack.displacement_moments("0.03", "0.08", compartment=0)          # one water
```

Any stored instant may serve as either end, the anchor included (its row is zero). On free
water `D(t)` answers the walk's diffusivity at every separation.

## K(t)

The kurtosis of the same per-walker difference, `K = <d⁴> / <d²>² - 3`:

```python
m = pack.displacement_moments("0.05", "0.09")
m["K"], m["K_se"]
```

K is a ratio, so its error is formed by the delta method on the ratio of means, from each
walker's influence value `(d⁴ - <d⁴>)/<d²>² - 2<d⁴>(d² - <d²>)/<d²>³` — the walkers at the
two times are never treated as independent. On free water K answers 0; in a sphere at long
times it answers -3/7.

## The views carry the column

`pack.at_length_scale(s)` scales the displacements by `s` (diffusivity by `s²`);
`pack.at_diffusivity(D)` moves every edge and instant to `t D / D'` — the moved times are
stated exactly in the view's descriptor, and a time outside the moved set is refused with
the nearest moved one; `pack.prefix(t)` drops the entries past `t`; `pack.walkers(a, b)` slices the column's
rows. The stored rows stay byte-identical through every view; the similarity is applied in
float64 when a phase or a moment is formed.
