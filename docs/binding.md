# Reversible binding from a free walk

A reflecting walk records the cumulative local time at the walls it encounters.
`ReplayPack.replay_binding` reads binding from it with a wall reactivity `kappa` in
m/s and a mean dwell `tau` in seconds. A walker binds when its contact reaches
an exponential threshold. It holds its position for the dwell, then resumes
the same stored path at the contact level it crossed.

The default start is free. For a bound or equilibrium start, give a `window`
of stored time in seconds and leave enough walk after it for the acquisition.
The reader draws bound starts in proportion to local time and uses paired
walker contributions for the equilibrium standard errors. The result gives
free, bound and total magnetisation vectors, bound share, standard errors
and effective walker counts. Choose `longitudinal="recover"` for recovery
toward equilibrium in both pools.

The draws depend on `seed` and on a walker's place in the pack alone, also where one
water of a tissue is read: two waters read with one seed share no draw. Another block
size or another processor may move a binding time in its last digits (1e-14 of
the walk), not who binds or how often.

The supported bound-share geometries are reflecting planes, a sealed cylinder
or sphere, water between concentric reflecting cylinders, packed sealed
cylinders and spheres (interior or exterior water), and sealed cylinders of
different radii. Above `kappa R/D = 1` and through 5, bound share is served
for free starts on planes, a sealed cylinder or sphere, the concentric
cylinders and equal-radius packed cylinders. Pulse trains are served for free,
bound and equilibrium starts on planes through `kappa R/D = 5`, and through 1
in sealed cylinders and between two concentric ones. Between packed cylinders,
of any number and any radii, they are served through `4.17e-4`: binding so weak
that only a molecule's total contact counts, and not where or when it touched.
Measured in five packings with two radii each. Here `R` is the half-width, the
radius, the inner radius of a sheath, and the largest of several.

A tissue whose walls let nothing through is read one water at a time:
`compartment` takes the pool id of the axons, the sheaths or the water between.
`kappa` holds at every wall that water touches. Loss of signal at those walls
enters as the `T2_free` of the water, `1 / (1/T2 + rho S/V)`, as long as
`rho R/D` is small. A pack may be walked at a higher diffusivity in a shorter
time and read by `at_diffusivity`.
`coverage_measurement` gives the measurement for the cell used by a read.

The vector read carries no surface relaxation or susceptibility field phase.
It requires zero frequency offset for the bound pool and banded contact. It gives
magnetisation, not positions: a gradient during or after binding is not read.

Bands are stored with few bits, so a stored curve wavers a little, also for a
molecule that has met no wall yet. The reader keeps the dips below the start as
it keeps the rises; cutting them off would bind such water. One walk between
planes at `kappa R/D = 3.1`, with a waver of 0.037 of a binding step `D/kappa`,
reads 0.0005 low in the early pulses of a train, and 0.0103 low with the cut.
The error that is left grows with the waver: 0.0038 at 0.11 of a step, 0.0084 at
0.37.

Binding is read from contact stored as sine bands; contact stored as a
running sum (`contact_sum`) is refused, `binding_contact_absent`.

The contact bands resolve a read from three band times after the start or
after the last RF pulse. The result flags earlier samples and reports an early
cohort error where measured. `contact_band_offset` gives the reference offset
separately from the RF step error and the sampling standard errors. The largest
offset measured in total longitudinal magnetisation was −0.0034 ± 0.0006, at
`kappa R/D = 1`, dwell `0.3 R²/D` and band time `T/K = 0.11 R²/D`, for one
pulse of 60 ms at 1030 Hz off resonance. One walk read with bands of 0.22,
0.11, 0.054 and 0.027 `R²/D` gave −0.0075, −0.0032, −0.0021 and −0.0018: the
part of the bands falls with the square of the band time and is about half of
the offset at 0.11. The rest, −0.0014 ± 0.0004 over three walks, does not
depend on their number. Most of it is the rounding of the stored contact, which
wavers there by half a binding step `D/kappa`: two other walks, rounded in the
same way, read 0.0012 lower at 1030 Hz and 0.0023 lower at 610 Hz than the same
walks unrounded. Unrounded they are 0.0010 ± 0.0003 low at 1030 Hz, for which no
cause is known. In pulse trains the offset was
−0.0012 ± 0.0002. At `kappa R/D = 0.2` and dwell `1.5 R²/D` it stayed within
the standard error in both. Take 0.005 beside the standard error as the error of
a read at `kappa R/D` up to 1. A coarser band than the reference is reported as
“not measured at this band”.

Comparing a pack with itself at half its bands does not bound its error.
The monotone projection does not consistently halve the early excess.

The contact detail of the SubstrateCommons packs `myelin-mosaic-10k-p30`,
`myelin-mosaic-10k-p16` (363 bands over 135 ms), `cactus-axons`
(`cactus_bundle00000_100ms`) and `permeable-slab` (256 bands over 100 ms)
resolves contact from about 1.1 ms, but those geometries are outside the
served cells, while the eight bands of `canonical-pores`,
`grey-matter-spheres`, `imperial-rocks`, `ling-sand-packs` and
`disco-replay` resolve contact only from 19 to 94 ms.

## One cylinder, two dwells

The [worked example](mt_from_a_free_walk.py) makes an unbound cylinder walk
with the CPU simulator and replays the same five-pulse train for two binding
settings. Both have an equilibrium bound share of 3/8. A radial finite-volume
solution gives an independent reference for the total longitudinal
magnetisation before each pulse and after the train. With the reader and
simulator installed, run it from the checkout.

```sh
OMP_NUM_THREADS=1 DMIPY_REPLAY_CPU_THREADS=1 JAX_PLATFORMS=cpu python docs/mt_from_a_free_walk.py
```

## A Z-spectrum

A pulse of constant amplitude is played exactly between a walker's binding
events, at any length and any offset, so a long weak saturation pulse costs no
more than a short one. The [Z-spectrum example](z_spectrum.py) reads the
longitudinal magnetisation after one pulse of 60 ms and 100 Hz from the walk of
the same cylinder, at nine offsets and two binding settings with the same bound
share.

With 8,000 walkers all of thirty points from 0 to 31 kHz lay within
0.0034 of the exact solution in the disk (diffusion by finite volumes, both
pools' Bloch equations); below 150 Hz, where the free water itself is
saturated, within 0.0006. At `kappa R/D = 1` two well-mixed pools would be
wrong by up to 0.026, because bound water exchanges with the water near the
wall. Both pools have zero offset of their own.

```sh
OMP_NUM_THREADS=1 DMIPY_REPLAY_CPU_THREADS=1 JAX_PLATFORMS=cpu python docs/z_spectrum.py
```

Binding at a wall that a molecule meets follows the surface interactions of
Monte Carlo simulators such as MCMRSimulator (Cottaar et al.), where a
molecule binds during the walk. That each walker may follow one path on a time
of its own is known from the theory of anomalous diffusion, and was used for
pulsed-gradient signals by Néel, Bauer and Fleury (Phys. Rev. E 89, 062121,
2014).
