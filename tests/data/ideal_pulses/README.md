# Idealised-pulse fixtures

Small packs in the writer's form (feature `position_integrals/2`, `docs/ideal-pulses.md`): one
column of instants and stretches, three numbers per entry and walker, both kinds referenced to
the walker's position at one named anchor time. The anchor is an instant entry whose row is
zero — no stream, no bytes per walker. Each entry's numbers are whole numbers of its stated
`number_step` at its `bits` depth, stochastically rounded on that lattice and losslessly coded
per entry with the lab's bitshuffle-zlib codec (`stream` and `chunks`). Times are exact
rational text.

- `free.rpk` — free diffusion, two waters (labels 0 and 1, D = 2.3 and 1.0 µm²/ms), 512
  walkers on a 5e-5 s grid to 0.1 s, anchor at 0.02 s, instants at 0, 0.01, 0.03, 0.05, 0.07 s,
  stretches over [0.03, 0.05] and [0.05, 0.07] s (equal durations, so a balanced lobe pair
  reads them). The path is exact in distribution at every grid time (Gaussian increments), so
  the instants carry no step error; the stretches are trapezoid sums on the 5e-5 s grid.
  Closed forms: pair signal `exp(-b D)` with `b = q² Δt`, MSD per axis `2 D Δt`, `D(t) = D`,
  `K = 0`.
- `sphere.rpk` — diffusion in a reflecting sphere of radius 5 µm, D = 2.3 µm²/ms, 512
  walkers on a 5e-6 s grid to 0.1 s, mirror reflection at the wall, uniform start, anchor at
  0.06 s, instants at 0, 0.05, 0.07, 0.09 s. All instants but the start lie past 4 R²/D, where
  positions are independent uniforms in the sphere to within e^-18, so the exact long-time
  limits apply: MSD per axis `2 R²/5` between any two of them (and from the anchor), `K = -3/7`
  per axis, pair signal `|F(q)|²` with the sphere form factor
  `F(q) = 3 (sin qR - qR cos qR) / (qR)³`.
- `ideal-position-example.rpk` — the writer's own example pack (dmipy-sim, 4096 walkers, free
  diffusion D = 2e-9, anchor at 0.01 s, instants at 0, 0.01, 0.1 s, stretches over [0, 0.01]
  and [0.09, 0.1] s), brought in as it is with its sha256 (`ideal-position-example.sha256`)
  and its maker (`make_example_pack.py`).
- `column-and-bands.rpk` — the writer's pack with the column **and** the ordinary position
  bands beside it (dmipy-sim, 2048 walkers, free diffusion D = 2e-9, anchor at 0.01 s,
  instants at 0, 0.005, 0.01, 0.015, 0.02 s, stretches over the four 0.005 s pieces between
  them, 16 bands per window at 400 Hz), made by `make_column_and_bands.py` with its sha256
  (`column-and-bands.sha256`). The column is the default; the bands are stored because the
  walk was walked with a caller-supplied envelope. An idealised sequence reads the column, a
  finite gradient the bands, and the result's plan names the source that answered.
- `cylinder.rpk` — the writer's pack of water sealed in one cylinder of radius 3 µm along z (dmipy-sim, 2048 walkers,
  D = 1.7e-9, anchor at 0.005 s, instants at 0, 0.005, 0.015, 0.045 s, stretches over [0.005, 0.015] and
  [0.035, 0.045] s), made by `make_cylinder.py`. Free along its axis and held across it, so a read that forgets the
  pack's orientation shows.

Regenerate the two small packs with `python tests/data/ideal_pulses/make_fixture.py` (writes
both packs and `SHA256SUMS`; the maker's `build_free` / `build_sphere` also serve the
repetition tests with fresh seeds). The tests check the sha256 of every file they open.
