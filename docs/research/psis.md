# PSIS sensitivity on heavy weighted reads: method note

A served weighted read whose weights have tail shape 0.5 <= k-hat < 0.7 carries `heavy_tail` and states
`psis_sensitivity`: how far its value would move if its few largest weights were Pareto-smoothed. The value served is
the raw self-normalised estimate, because on these reads the raw standard error is calibrated (Sec. 3). Script:
`tools/research/psis_validate.py`; results: `docs/research/psis_results/`.

## 1. What `psis_sensitivity` states

### 1.1 The statement

`WeightsReadPlan.psis_sensitivity` holds three numbers per served observable:

| key | value |
|---|---|
| `psis_shift` | the Pareto-smoothed self-normalised estimate minus the raw one (`sum W F / sum W`) |
| `psis_shift_over_se` | `psis_shift` over the read's stated standard error (None where that is 0) |
| `psis_sigma` | the scale of the generalized Pareto law fitted to the read's largest weights |

- It appears on exactly the reads that carry `heavy_tail`: served, with `KHAT_FLAG <= k-hat < KHAT_REFUSE`
  (0.5 <= k-hat < 0.7). Every other read states none.
- It never enters a served value, standard error, term, flag, count or refusal. These are bit-equal with and without
  it; `read_plan(..., psis_sensitivity=False)` skips it.

### 1.2 The smoothing

Pareto-smoothed importance sampling (PSIS) as in Vehtari et al. (2024), with the reader's own tail fit
(`reader.pareto_smooth`). For one weight vector `W_1..W_S`:

1. **Tail.** `M = min(0.2 S, 3 sqrt S)` (`reader.pareto_tail_size`). In a stable sort, `u` is the (M+1)-th largest
   weight and the `M` largest are the tail.
2. **Fit.** The generalized Pareto law is fitted to the tail's positive exceedances over `u` by the Zhang-Stephens
   (2009) method, exactly as `pareto_khat_fit` does: shape `k_raw`, scale `sigma = -k_raw / theta` (at `theta = 0`
   the exponential member, `sigma` the mean exceedance).
3. **Regularise.** `k = (m k_raw + 10 x 0.5) / (m + 10)`, with `m` the number of positive exceedances. This is the
   k-hat the reader's gate uses.
4. **Smooth.** The `M` largest weights are replaced, in rank order, by `u + F^-1((z - 1/2) / M; k, sigma)`,
   `z = 1..M`, each capped at the largest raw weight (the truncation of the paper's reference implementations).
5. **Shift.** `psis_shift = sum W~ F / sum W~ - sum W F / sum W`.

A tail with no spread is not smoothed. The smoothing runs once per weight vector: `reader.WeightsTail` holds one
vector's fit and smoothed weights and is shared by every observable read on them. `reader.pareto_smooth` equals the
script's `psis` bit for bit (`tests/test_weights_psis_sensitivity.py`).

## 2. The served read

- **Estimate.** `control_variate(F, W)`, algebraically the self-normalised `sum W F / sum W`.
- **Standard error.** `stratified_se(W (F - beta))`, i.e. `std(W (F - beta)) / sqrt(S)` per stratum. On a heavy read
  it is the sample's standard error, not a finite-variance SD.
- **Tail gate.** k-hat above 0.5: flag `weights_tail_heavy` and `heavy_tail`. k-hat at or above `khat_threshold(S)`
  (0.7 at pack sizes): refused, `weights_tail_too_heavy`.

## 3. Measured coverage on the heavy band

**Reads.** 539 served reads of a 30-cell pack with 0.5 <= k-hat < 0.7, 18,632 observables (40 at 60 ms, 24 at
135 ms, real and imaginary); 356 reads at 60 ms, 183 at 135 ms. By substrate family: log-normal 0.75 239, log-normal
1.0 182, damaged 77, log-normal 0.5 22, uniform 13, damaged (extension) 6. Each cell's weights were re-finished on all
of its voxel's walkers (about 90-98 k), single-design log weights combined by the balance heuristic at the pack's
stored share (beta 0.79).

**Reference and sub-reads.** The reference is the full-N raw read of the same cell. Sub-reads are stratified disjoint
parts at N/4 and N/16 (each design's share kept, so the balance-heuristic weight is unchanged), two random partitions
each. Because the reference contains each sub-read, the error of a sub-read against it has variance
`(1 - 1/K) se^2`, and a 95 % interval from the sub-read's SE covers with nominal probability
`2 Phi(1.96 / sqrt(1 - 1/K)) - 1`: 0.976 at N/4, 0.957 at N/16.

| sub-reads whose own k-hat is in the band | N/4 | N/16 |
|---|---|---|
| sub-reads (cells) | 2,264 (441) | 6,161 (436) |
| sub-read k-hat 5 / 50 / 95 % | 0.51 / 0.58 / 0.68 | 0.51 / 0.58 / 0.68 |
| **95 % coverage, raw SE** (nominal) | **0.974** (0.976) | **0.953** (0.957) |
| 95 % coverage, PSIS SE | 0.974 | 0.952 |
| RMSE raw / PSIS | 4.54e-3 / 4.57e-3 | 1.04e-2 / 1.01e-2 |
| **RMSE ratio PSIS / raw** | **1.005** | **0.974** |
| share of observables where PSIS has the lower RMSE | 0.46 | 0.73 |

- No substrate family gains more than 4 % RMSE from smoothing; the best group (135 ms, N/16) has ratio 0.935.
- The median per-observable bias against the reference is 0.001-0.02 sub-read SE, with no sign different from raw.
- At full N the smoothed value moves from the raw one by a median of 0.06 SE; per observable the 95th percentile is
  0.27 SE and the largest 0.97 SE (none above 1 SE); the largest absolute move is 3.4e-3.

**Exact-truth synthetic check** (`psis_results/synthetic.json`). Weights `W ~ Pareto(alpha = 1/k)`, k 0.5-0.69,
S 5.8 k-93 k, observable `h = 1{W > c}` (c = 5, 50), whose expectation `c^(1 - alpha)` is exact; 400 draws per case.
The observable lives in the tail, the worst case for a tail modification.
- PSIS is biased low by 0.2-1.1 SE, growing with k, against a raw bias of 0-0.6 SE.
- Its RMSE is lower everywhere (ratio PSIS / raw 0.47-0.92).
- Its 95 % coverage is 0.68-0.94, against raw's 0.71-0.95.

**Why the raw estimate is served.** On the heavy band the raw SE is calibrated: its 95 % intervals cover at the
overlap-corrected nominal rate. Smoothing does not lower the RMSE there (ratio 1.005 / 0.974), and where the
observable depends on the weight inside the tail it adds a low bias that its SE does not carry. The smoothed value is
therefore stated as a sensitivity, never served.

## 4. Limits

### 4.1 The reference

- **No larger-N native reference.** The reference is the split sample's own full-N read, so bias is measured from
  N/4 or N/16 to N, not to infinity. A tail bias falling like `S^-(1/k - 1)` is understated by `16^-(1/k - 1)`,
  15-30 % at k 0.6-0.69. Against its own full-N value the raw estimator's bias is near 0 by construction.
- **k-hat is not stable under subsampling.** At N/16, 36 % of the sub-reads fall in the band (median sub-read k-hat
  0.46 among those below 0.7); at N/4, 5 % exceed 0.88. The heavy tail of a full-N read is often a handful of walkers,
  so the sub-read results describe reads that are heavy at that size, not the same tail.
- **The band selection** (sub-reads whose own k-hat is in the band) enters the per-observable bias; it moves raw and
  PSIS alike.
- **The cells are not a random sample:** one pack at one balance-heuristic share; log-normal 0.75 / 1.0 the 30
  voxels per placement set with the most heavy cells; the other families on 11 voxels.
- **The synthetic check is one tail law** (exact Pareto) **and one extreme observable.** It shows the mechanism, not
  the pack's rates.

### 4.2 Bias bounds

Under the fitted law the `M` tail walkers carry expected mass `M (u + sigma / (1 - k))`; the smoothed tail carries
less, `T~`. The difference `D(k) = M (u + sigma / (1 - k)) - T~` is weight the smoothed read never carries, and to
first order the smoothed value is off by `-eps (h_bar - mu~)`, `eps = D / (sum W~ + D)`, where `h_bar` is the mean
observable of the walkers behind `D`. A per-read bound is

```
|bias| <= eps_hi H + L / ESS~,   eps_hi = max |eps(k)| over k in {k-hat - 1.96 se_k, k-hat, k-hat + 1.96 se_k},
                                 se_k = (1 + k) / sqrt(M),   L = F_max + |mu~|
```

assuming the top-M weights follow the fitted law beyond `u` with `sigma` held at its fit, and the true shape within
the asymptotic interval. Three choices of `H`, by what they assume about the unseen tail's observable:

| bound | H | assumes the unseen tail's h | median / PSIS SE (N/4, N/16) | bias beyond bound + 2 noise |
|---|---|---|---|---|
| tail-mean | `abs(mean_top-M(F) - mu~)` | has the top-M walkers' mean | 0.32, 0.32 | 1.8 %, 1.6 % |
| range | `max_top-M abs(F_i - mu~)` | lies within the top-M walkers' range | 5.3, 6.7 | 0.03 %, 0 |
| hard | `L` | lies within the observable's a-priori range | | |

- **The narrow (tail-mean) bound is invalid.** In the synthetic check it fails whenever `h` depends on the weight
  inside the tail; on the pack the bias exceeds it, beyond noise, for 1.6-1.8 % of band observables.
- **The range bound holds** (synthetic: the mean bias is covered in 30 / 30 cases) **but is wide:** a median of
  5-7 SE on sub-reads. At full N its median over cells is 0.017, and it exceeds the certificate's `sd_limit` 0.01 on
  74 % of the heavy cells; stating it would refuse most heavy reads served today.
- **Bias-corrected PSIS** (`mu~ + eps (h_top - mu~)`) is no better than PSIS, and its RMSE over all N/4 sub-reads is
  2.9 x raw.

No bound is stated; `psis_sensitivity` makes no bias claim.

### 4.3 Cost

`psis_results/timing.json` (median of 15, 2 threads, numpy; ms):

| S | k-hat fit | sort + fit + smooth | 40 observables, raw / smoothed | smoothing added over the fit |
|---|---|---|---|---|
| 5,800 | 0.32 | 0.62 | 4.7 / 5.4 | 0.4 |
| 23,000 | 1.6 | 2.4 | 6.9 / 10.4 | 1.9 |
| 93,000 | 5.8 | 12.0 | 80 / 95 | 9.6 |
| 200,000 | 11.8 | 30.2 | 86 / 122 | 24.7 |

The sensitivity costs one smoothing per heavy weight vector (about 10 ms at S = 93 k: a full stable sort plus the
fit) and two dot products per observable, about 20 ms per heavy read group. A caller that reads observables one at a
time without sharing a `WeightsTail` pays the smoothing per observable.

## 5. Reproducibility

`tools/research/psis_validate.py` holds the reference smoothing (`psis`), the self-normalised estimate and SE
(`snis`), the bias bounds (`bias_bound`) and three stages. Seeds are fixed (`--seed 20261207`).

```
python tools/research/psis_validate.py synthetic --out synthetic.json --synth-reps 400
OMP_NUM_THREADS=2 python tools/research/psis_validate.py timing --out timing.json
python tools/research/psis_validate.py validate --cells-dir CELLS --signals-dir SIGNALS --out validate.json --reps 2
```

| results file | stage | input |
|---|---|---|
| `synthetic.json` | `synthetic` | none: numpy only; about 10 min |
| `timing.json` | `timing` | this tree's reader; the times depend on the machine |
| `validate.json` | `validate` | per-voxel cell files and observables (below); not shipped |

- **`validate`'s inputs are lab-internal and not shipped.** `--cells-dir` holds one `.npz` per voxel: `logw`
  `(n_cells, S)` float32 log weights, `cells` (`"target|window|k-hat"` per row), `design` `(S,)` the walkers' design
  labels, and `v` the voxel index. `--signals-dir` holds `vox<v>.npz` with `F60` and `F135` `(n_obs, S)`, the
  per-walker observables. They were produced from the pack's walks by tooling that is not part of this repository;
  the script checks each cell's k-hat against the reader's `pareto_khat` to 1e-9. The run takes about 4 min.
- **`validate.json`** holds the method, the pooled `summary` per split and domain (`all`, `band`, `rule`: smoothed in
  the band, raw below it), `by_group` (per family, window and k-hat bin), and per cell its family, window, full-N
  k-hat, S and full-N shift and bound maxima. It carries no cell or file identifiers. The current script also writes a
  per-cell `k_scan` and `full_se_s_max`, which the shipped file does not hold.

## References

- Vehtari, A., Simpson, D., Gelman, A., Yao, Y., Gabry, J. (2024). Pareto smoothed importance sampling. *Journal of
  Machine Learning Research* 25(72), 1-58.
- Zhang, J., Stephens, M. A. (2009). A new and efficient estimation method for the generalized Pareto distribution.
  *Technometrics* 51(3), 316-325.
