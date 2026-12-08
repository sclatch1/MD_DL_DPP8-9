# Saliency notebook and implementation review

Reviewed 18 November 2026 against the current repository. This is a code-level review plus small synthetic execution checks, not a validation of trained models or molecular conclusions.

## Current entry points

This document records the earlier code review. The experiment now runs entirely
from the terminal on saved image safetensors:

- `python -m src.cli.saliency_images`: trained-model attributions and previews.
- `python -m src.cli.sanity_check_layers`: independent SCNN layer randomization,
  all three attribution methods, and Adebayo metrics with mean/std summaries.

Both commands share `load_model`, `load_images` and `run_methods` from
`src/cli/saliency_images.py`. The unused PDB-manifest experiment and duplicate
helpers have been removed. See `docs/sanity_checks_functions.md` for the current
function descriptions and configuration. No notebook or PDB files are required.

## Overall assessment

The Captum wrapper is a useful foundation. The surrounding pipeline does **not** yet meet the standard needed to trust its evaluation summaries or biological aggregation. Several issues are concrete correctness defects, not style preferences.

Good choices already present:

- Captum implements the attribution algorithms instead of handwritten approximations.
- `_prepare_model()` sets evaluation mode and clears model gradients.
- The wrapper resolves an omitted target to the original model prediction. This is wrapper behavior; raw Captum does not automatically select the predicted class.
- Integrated Gradients can return its convergence delta and exposes internal batching.
- Deterministic PDB preprocessing shares the coordinate normalization code used for training.
- The worker design loads models once per GPU, rather than once per frame.

## Confirmed correctness problems

| Priority | Location | Problem and consequence |
|---|---|---|
| High | `src/training/utils.py:20` vs `src/utils/resolvers.py`, `_load_state_dict` | Trainer saves a full model object using `torch.save(model, ...)`; the attribution loader rejects anything except a dictionary. Current trainer checkpoints cannot pass that loader as written. The saved-image CLI loader supports trusted module and state-dict formats. |
| High | `interpretability_executer.py:426–440` | Per-method means are saved in `insights[method]['average']`, but the rendering loop uses the outer variable `avg_attribution`. All average plots can use the last method's mean. |
| High | `interpretability_executer.py:402–410, 449–511` | Prediction, probabilities, true label and prefix are overwritten in the first frame loop and reused in the later plotting/deletion loop. Earlier frames can be labeled or compared against the last frame. |
| High | `interpretability_executer.py:461–462` | Perturbation validation reconstructs inputs from saved PNGs. Quantization changes the input before masking; evaluate the original floating-point tensor instead. |
| High | `aggregate_replicas.py:20,49` | `residue_dir` is reset inside each replica iteration but outputs are produced outside that loop. Earlier replicas are discarded; output reflects the final iterated replica. |
| High | `aggregate_replicas.py:45–53` | Counts only B-factors rendered exactly `100.00` after per-frame normalization, i.e. near-maximal scores rather than a significance test. Counts atoms, not unique residues per frame; `max()` also fails on empty counts. |
| High | `src/experiments/interpretability.py:340,399` | Calls `initialize_dataloaders(..., keep_all_columns=True)` although the current signature has no such parameter. It also passes raw `batch['data']` into the image model without current preprocessing. |
| High | `src/experiments/interpretability.py:228–245` | `apply_method(..., *args)` makes `args` a tuple, then accesses `args.n_steps`; IG fails. Guided Backprop is offered but the current wrapper has no `guided_backprop` method. |
| Medium | `interpretability_executer.py:390` and PDB writer | Reuses the first sample's atom count. The writer truncates mismatched score arrays without validating exact parser-to-PDB record correspondence. Alternate locations / multiple models require explicit atom identity handling; raw record order is not guaranteed to match selected parser atoms. |
| Medium | `interpretability_executer.py:536` | Perturbation summary includes the artificial `average` entry in its denominator and reports prediction retention, not ground-truth accuracy. |
| Medium | `interpretability_executer.py`, `main` | `--methods` is parsed but all three methods are constructed unconditionally. Single-PDB export also uses the PDB stem rather than the original path, and its average path assumes a directory. |
| Medium | `run_interpretability_all_trajectories.py`, `already_completed` | A fixed image-file count is used as a completion test. It does not establish successful processing of the requested frames, checkpoint or parameters. Worker failures are printed without making the parent fail; aggregation can follow partial results. |

## Methodological limitations

1. **Target consistency:** Keep the original target fixed during deletion and randomization. Averaging explanations for different predicted classes answers a mixed question. Save each target and stratify before aggregating.
2. **Signs:** `abs().sum(channels)` is magnitude, not positive evidence. Preserve raw signs; use signed IG sums for completeness. Mean signed attribution and mean absolute attribution are different summaries.
3. **Reference choice:** IG and current Occlusion default to zero. In normalized coordinate space this is not a physically realistic molecule or literal atom removal. Probe another reference and state the interpretation explicitly.
4. **Occlusion unit:** `(1,patch,patch)` alters one coordinate channel at a time. `(3,1,1)` would alter all channels of an atom. These are different interventions. Grid patches also need not correspond to spatially adjacent atoms in 3D.
5. **Sanity checks:** Attractive heatmaps are insufficient. The current CLI runs independent layer randomization with signed/absolute Spearman, SSIM and HOG Pearson metrics. Progressive layer randomization and shuffled-label retraining are separate experiments.
6. **Mapping and independence:** Only average atoms/residues with established correspondence. Match chain, residue/insertion ID, atom name and any alignment explicitly, particularly across DPP8/DPP9 or different ligands. Use trajectories/replicas as evaluation units; neighboring frames are correlated.
7. **Padding and truncation:** Exclude padding from atom rankings. Saved image atom counts reflect any earlier preprocessing truncation; the CLI validates counts and padding but cannot recover truncated atoms. Attribution is with respect to normalized encoded coordinates, not a derivative through raw-coordinate parsing/normalization.
8. **Normalization:** A score above 0.8 times the maximum does not mean the top 20% of atoms. Per-map normalization makes colors comparable visually but not numerically between methods or frames.
9. **Resources:** Coordinate-wise 1×1 Occlusion requires 84,672 perturbations per 168×168 input. The original `perturbations_per_eval=2048` can consume substantial memory. The new default is 8; benchmark before scaling. The old executor materializes entire directories and retains attribution results, while the new runner processes one frame at a time.

## Current full-data path

```bash
python -m src.cli.sanity_check_layers \
  --image-dir /path/to/saved/images \
  --checkpoint /path/to/trusted_SCNN_checkpoint.pth \
  --output-dir /path/to/new_output_directory \
  --split train --seeds 42 43 44 --device cuda
```

This visits all matching saved image files and every row within them. It writes
individual metrics, mean/std summaries, settings and a completion marker.
Use `--save-attributions` to retain raw maps. Use a new directory for each run.
No real full-data run has been launched locally; `/project_antwerp` is absent.

## Verification

Current regression checks are in `tests/test_layer_randomization.py` and
`tests/test_adebayo_metrics.py`. They cover independent resets, fixed targets,
aggregation, image streaming and similarity metrics. Full spatial-metric tests
require scikit-image from `requirements-interpretability.txt`. The earlier
PDB/notebook-specific checks no longer describe the active pipeline.

## References

- https://captum.ai/api/integrated_gradients.html
- https://captum.ai/api/occlusion.html
- https://papers.neurips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html
