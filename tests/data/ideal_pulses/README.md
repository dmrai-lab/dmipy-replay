# Idealised-pulse fixtures

Small packs in the form of `docs/ideal-pulses.md`: one column of instants and stretches, three numbers
per entry and walker, both kinds referenced to the walker's position at one named anchor
time. The anchor is an entry in the list — the zero row — and costs no bytes per walker, so
the stored array has one row fewer than the entry list. Entries are whole numbers of a
stated step (2^-33 m, and 2^-33 m s for stretches), rounded to nearest and stored
losslessly in float32 (the step is a power of two and every multiple fits the mantissa; the
maker asserts both). Times are exact decimal text.

- `free.rpk` — free diffusion, two waters (labels 0 and 1, D = 2.3 and 1.0 µm²/ms), 512
  walkers on a 5e-5 s grid to 0.1 s, anchor at 0.02 s, instants at 0.01, 0.03, 0.05, 0.08 s,
  stretches over [0.03, 0.05] and [0.05, 0.08] s. The path is exact in distribution at every
  grid time (Gaussian increments), so the instants carry no step error; the stretches are
  midpoint sums on the 5e-5 s grid (the writer's own rule) and carry that rule's integration
  error, well inside the tests' Monte Carlo tolerances. Closed forms: pair signal
  `exp(-b D)` with `b = q² Δt`, MSD per axis `2 D Δt`, `D(t) = D`, `K = 0`.
- `sphere.rpk` — diffusion in a reflecting sphere of radius 5 µm, D = 2.3 µm²/ms, 512
  walkers on a 5e-6 s grid to 0.1 s, mirror reflection at the wall, uniform start, anchor at
  0.06 s, instants at 0.05, 0.07, 0.09 s. All instants lie past 4 R²/D, where positions are
  independent uniforms in the sphere to within e^-18, so the exact long-time limits apply:
  MSD per axis `2 R²/5` between any two instants (and from the anchor), `K = -3/7` per axis,
  pair signal `|F(q)|²` with the sphere form factor `F(q) = 3 (sin qR - qR cos qR) / (qR)³`.
  The walk's own step error (5e-6 s grid, mirror reflection) is inside the tests' Monte
  Carlo tolerances; the single-time position moments match the uniform ball within them.

Regenerate with `python tests/data/ideal_pulses/make_fixture.py` (writes both packs and
`SHA256SUMS`; the maker's `build_free` / `build_sphere` also serve the repetition tests with
fresh seeds). The tests check the sha256 of every file they open.
