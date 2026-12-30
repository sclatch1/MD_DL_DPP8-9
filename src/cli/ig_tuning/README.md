# Tune Integrated Gradients

Run from the repository root on the GPU you plan to use for attribution.
Each model gets its own run and timing budget. Use the same checkpoint and
histogram later with `src.cli.trained_maps`.

```bash
python3 -m src.cli.ig_tuning --model scnn
python3 -m src.cli.ig_tuning --model dcnn
```

By default the runner loads the latest checkpoint, the corresponding normalized
RGB validation frames and the existing model-specific histogram. Override them
with `--checkpoint`, `--image-dir` and `--rgb-histogram`. To keep the test set
out of the reference distribution, use a training-only histogram. These
commands create separate files. Run them once if needed.

```bash
python3 -m src.rgb_distribution --input-dir dataset/rgb_scrambled --splits train --output dataset/rgb_distributions/scrambled_train.safetensors
python3 -m src.rgb_distribution --input-dir dataset/rgb_unscrambled --splits train --output dataset/rgb_distributions/unscrambled_train.safetensors
python3 -m src.cli.ig_tuning --model scnn --rgb-histogram dataset/rgb_distributions/scrambled_train.safetensors
python3 -m src.cli.ig_tuning --model dcnn --rgb-histogram dataset/rgb_distributions/unscrambled_train.safetensors
```

## Control compute time

| Option | Default | Effect |
| --- | ---: | --- |
| `--max-minutes` | 60 | Total tuning budget for one model |
| `--max-config-minutes` | 15 | Limit for an individual stage, including its pilot |
| `--max-shard-hours` | 1 | Reject steps projected to exceed this time per 1,000 production frames |
| `--frames-per-class` | 100 | Maximum number of validation frames per true class |
| `--check-per-class` | 2 | Balanced subset for the finer reference, baseline draws and layer reset |

For a shorter trial, use a smaller sample and tighter budgets.

```bash
python3 -m src.cli.ig_tuning --model dcnn --frames-per-class 10 --max-minutes 15 --max-config-minutes 4 --max-shard-hours 0.5
```

1. The runner reads labels and samples without replacement across validation
   shards. The stored RGB files lack trajectory and replica IDs. Shard
   coverage cannot guarantee independent trajectories.
2. On one frame it benchmarks batch size 1 and the model's candidate sizes at
   up to 50 points. After warm-up it uses the fastest median of three trials
   agreeing with batch 1 (`atol=1e-6`, `rtol=1e-4`). An out-of-memory error
   stops larger batch trials.
3. It times the reference and each candidate on one frame per class. If
   necessary, it reduces the common sample in complete five-frame rounds to
   fit the reference within the stage budget and roughly one third of the
   remaining time. It keeps the pilot results. If every candidate is too slow,
   it stops here.
4. Production time is estimated from one trained IG calculation per frame
   plus one IG and one map comparison per default reset layer. This estimate
   includes the tuning comparison's extra top-atom calculation and excludes
   disk I/O, histogram sampling and model setup. Actual times and available
   memory can differ with all reset models loaded. Check one production shard
   before launching a large run.
5. The runner checks elapsed time between frames and batch trials. An ongoing
   attribution, data loading or report writing can finish after the deadline.
   Incomplete or over-budget settings cannot win.

## Interpret the results

The default step counts are 10, 25, 50, 100 and 200. Each uses the trained
prediction's logit, a fixed per-frame joint RGB draw (base seed 42), zero
padding and Gauss–Legendre integration. The 300-point reference is reused
across candidates and checked against 600 points on the smaller subset.
Change the grid with `--steps` and `--reference-steps`.

The smallest affordable step count must pass all of these experimental
thresholds. They are defined in `metrics.py`.

| Measure | Required value |
| --- | ---: |
| Median relative completeness error | < 1% |
| 95th percentile relative completeness error | < 5% |
| Median signed and absolute coordinate Spearman correlations | Both ≥ 0.99 |
| Median overlap of the top 1% of valid atoms | ≥ 95% |

Relative error is 100 × absolute Captum delta / absolute target logit
difference. Gaps at or below 1e-6 are reported separately using absolute
deltas. A run with no usable relative errors, or any undefined required
ranking, cannot pass. Atom scores follow the project's deletion/insertion
normalization. SSIM and HOG Pearson are reported as additional diagnostics.

A failed reference check prevents selection. After selection, seeds 43–46
are compared with seed 42 on the same small subset. Class rankings average
atom relevance within each true label and atom count. Equal counts alone do
not establish atom identity, so interpret these rankings only where ordering
matches. The runner verifies the selected steps against the reference on
one independently reset convolution, holding the trained target fixed.
Review `reset_converged` and seed sensitivity separately before using the
setting for randomization. Use `--check-layer` to choose another layer,
`--skip-reset` to omit that check or `--sensitivity-seeds` with no values to
skip extra draws.

## Outputs

Each run creates a new directory under `output/ig_tuning/<MODEL>/<timestamp>`.
Use `--output-dir` for a specific new directory.

- `summary.json` records settings, sample counts, timings, exclusion reasons,
  metrics, sensitivity checks and the trained-model selection. If
  `selected_steps` is null, there is no recommendation.
- Completed stages write compact per-frame `.safetensors` tables readable with
  `src.interpretability.results.load_rows`. Full IG maps stay in memory only.
- `convergence.png` and `stability.png` show completed candidates with defined
  scores. The dashed lines indicate the median thresholds.

Pass the printed `--steps` and `--ig-batch-size` to `src.cli.trained_maps`.
Production configuration files are never edited. To plot two completed runs
together, supply their summary paths.

```bash
python3 -m src.cli.ig_tuning.plot path/to/SCNN/summary.json path/to/DCNN/summary.json --output-dir output/ig_tuning/plots
```

Run the synthetic CPU tests with `python3 -m unittest src.cli.ig_tuning.test_tuning`.
