# Thesis: Molecular Dynamics Trajectory Embeddings

Short README for the repository used in the Master's thesis project on learning embeddings for molecular dynamics trajectories.

**Contents:**
- **Description:** high-level project goals and approach
- **Getting started:** environment and dependencies
- **Usage:** data, training, experiments, interpretability
- **Project structure:** key folders and files
- **Notes:** tips for common tasks

---

## Description
- **Goal:** Build and evaluate trajectory-level embeddings for molecular dynamics data to support downstream tasks (classification, clustering, interpretability).
- **Approach:** Preprocess molecular trajectory data, train models CNNs to produce embeddings, and analyze downstream performance and interpretability.

---

## Getting Started

### Python Environment
- Recommended: Python 3.11/3.12 (project contains an image configured for Python 3.12).
- Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Installation
- Install standard dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- For interpretability tasks, use `requirements-interpretability.txt`.

### Local Jupyter on Apple silicon (uv)

From the repository root on an M-series Mac:

```bash
uv venv --python 3.12 .venv-mac
uv pip install --python .venv-mac/bin/python -r requirements-mac-notebook.txt
.venv-mac/bin/python -m jupyter lab
```

In a notebook, select the environment's Python kernel and check the available device:

```python
import torch
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(device)
```

When calling the sanity-check CLI locally, pass `--device mps` explicitly if
the check prints `mps`; its automatic default only detects CUDA or CPU.

---

## Usage
### .env file 
The following environment variables should be set in a `.env` file in the project root directory. This is important for running experiments and scripts. 
```sh
COMPRESSED_DATASET_DIR=/project_antwerp/dataset/compressed_dataset_development/ # the directory containing all the tarred (gz) pdb archives
COMPRESSED_EXTERNAL_DATASET_DIR=/project_antwerp/dataset/compressed_dataset_external/
DATASET_DIR=/project_antwerp/dataset/arrow_dataset/ # directory storing the dataset (arrow) files after converting the pdb files
SAFETENSOR_DIR=/project_antwerp/dataset/safetensors/ # tensor files containing dataset and labels ready for training
OUTPUT_DIR=/project_antwerp/MD_DL_DPP8-9/output/ # directory to which to store output (models and interpretability)
HF_HOME=/project_antwerp/temp/hf_cache/ # change the cache directory for huggingface datasets library, important such that gpulab root does not get cluttered (it will stop your job)
HF_DATASETS_DISABLE_PROGRESS_BARS=1 # disable progress bars as gpulab is not interactive and output is messed up
```


### Data Handling
- The data pipeline is implemented in `src/data_preprocessing/` and `src/data_loading/`. 
- The pipeline converts raw molecular dynamics trajectory data (PDB files) in `${COMPRESSED_DATASET_DIR` and `COMPRESSED_EXTERNAL_DATASET_DIR` into a format suitable located  for model training (Arrow datasets in `DATASET_DIR` and Safetensors in `SAFETENSOR_DIR`).

Configure `.env` before preprocessing the raw dataset.
```bash
python3 -m src.data.data_preprocessing.complete_data_preprocessing_pipeline
```


### API Documentation
- Generate HTML documentation from the `src/` docstrings using Sphinx

**Sphinx Documentation**
The project also supports generating comprehensive documentation using Sphinx. See [`docs/docs_readme.md`](docs/docs_readme.md) for detailed instructions on setting up and building Sphinx documentation.

### Running Experiments
- On GPULab, `run_command.sh` sources `setup_script_fetch.sh`, which resets the checkout to `origin/main` before running the command.
- Many experiments are implemented under `src/experiments/`.
- Example: run the simple CNN experiment (uses the workspace venv or Docker task):

```bash
python3 -m src.experiments.scnn
```



## Project Structure

### Key Folders and Files
- `docs/` : Sphinx documentation
  - `docs/docs_readme.md` : instructions for generating Sphinx documentation
  - `docs/source/` : Sphinx source files
  - `docs/build/` : generated HTML documentation
  - `Dockerimage/` : Docker image files and instructions
- `src/` : source code
  - `data_preprocessing/` : preprocessing pipelines
  - `data_loading/` : dataset loaders
  - `experiments/` : experiment entry points and scripts
  - `model_training/` : model implementations and training utilities
  - `utils/` : helper utilities and common functions
  - `interpretability/` : interpretability scripts
  - `models/` : model definitions and architectures 
- `output/` : trained models, plots, and profiling outputs
---
## Docker Image

### Building the Docker Image

This project provides a Docker image for reproducible environments with PyTorch GPU support. See [`dockerimage/dockerimage_readme.md`](dockerimage/dockerimage_readme.md) for detailed instructions.

## Notes & Tips

### Environment Setup
- Ensure all necessary source code files are in the `src/` directory and importable.

### Quick Commands Reference
- Run data preprocessing pipeline: `python3 -m src.data.data_preprocessing.complete_data_preprocessing_pipeline`
- Start training: `python3 -m src.experiments.scnn`
- Test trained model: `python3 -m src.cli.test_model --checkpoint PATH --splits external`
- Run interpretability analysis: `python3 -m src.interpretability.run_interpretability_all_trajectories`



- Example usage: `cat example_usage.txt`

### Tune Integrated Gradients

Run `python3 -m src.cli.ig_tuning --model scnn` or `python3 -m src.cli.ig_tuning --model dcnn`
on the intended GPU. The [tuning guide](src/cli/ig_tuning/README.md) explains the
validation sample, timing limits, convergence checks and plots. Tuning leaves
production defaults and existing maps unchanged.

### Sharded attribution runs

Run `trained_maps` once per split and attribution method. Each command creates
its own directory under `output/SCNN/val/` in this example.

```bash
python3 -m src.cli.trained_maps --model scnn --image-dir dataset/rgb_scrambled --splits val --methods saliency
python3 -m src.cli.trained_maps --model scnn --image-dir dataset/rgb_scrambled --splits val --methods integrated_gradients
python3 -m src.cli.trained_maps --model scnn --image-dir dataset/rgb_scrambled --splits val --methods rise
```

Saliency-only runs process up to 64 frames per batch within each shard.
Use `--batch-size 1` for single-frame processing or reduce the batch size
to fit GPU memory. Runs including Integrated Gradients or RISE use one
frame at a time. Each job keeps one independently randomised model per
selected layer on the device and reuses it across batches, shards and splits.

By default the command processes all shards in the split. Use `--shard-start`
and `--shard-end` to select a subset. For a trial or repeat run, choose a
fresh model directory with `--output-dir`. Existing split/method directories
are never overwritten.

- `saliency_maps/shard_0000.safetensors` stores trained maps of shape
  `[frames, channels, 168, 168]`, with three channels for gradients and one
  for RISE. It includes labels, targets, logits, atom counts, source
  indices, RGB batch references and checksums, and the IG delta when applicable.
  Keep the original RGB files at their recorded paths.
- `layer_randomization/shard_0000.safetensors` stores four similarity measures,
  randomized predictions, target logits and optional absolute IG deltas in the
  same frame order. Each tensor has shape `[frames, layers]` with the default
  seed 42. Use `--seed` to choose one other seed. No randomized maps
  or self-comparisons are saved.
- `settings.json` records the common protocol. `COMPLETED.json` reports
  the number of frames processed in each shard.

### Concurrent ranges in one output directory

Give every job both bounds. The start is inclusive and the end is exclusive.
For 219 training shards, submit the following command separately with bounds
`0 55`, `55 110`, `110 165` and `165 219`, keeping all other settings identical.

```bash
python3 -m src.cli.trained_maps --model scnn --image-dir dataset/rgb_scrambled --splits train --methods saliency --shard-start 0 --shard-end 55 --output-dir output/SCNN
```

Jobs share `settings.json` and the two shard directories. Each job reserves
its range before attribution starts (for example `settings_0000_0055.json`)
and publishes its own `COMPLETED_0000_0055.json` on success. Overlapping ranges,
different checkpoints or settings, and unbounded jobs cannot join an existing
range run. A failed job retains its reservation to protect partial results.
Use a fresh output directory for retries or trials with `--limit`, which
reserves the entire requested range even if it writes only a few frames.

Wait for every expected completion file before running deletion/insertion or
aggregation. Both commands read the shared shard directories directly.

After a run finishes, aggregate its metric shards on CPU. The summary contains means, sample
standard deviations and counts of valid, undefined and total observations
per layer and metric across frames.

```bash
python3 -m src.cli.aggregate_metrics --input-dir output/SCNN/val/saliency/layer_randomization
python3 -m src.interpretability.plot_sanity output/SCNN/val/saliency
python3 -m src.cli.deletion_insertion --maps-dir output/SCNN/val/saliency/saliency_maps --methods saliency
```

### Independent SCNN layer sanity checks

See the [function and configuration guide](docs/sanity_checks_functions.md) for
an explanation of every sanity-check function and where to change defaults.

RISE draws 4,000 independent 84 × 84 binary masks per job with keep
probability 0.9. It upsamples them bilinearly and randomly crops to 168 × 168.
One mask blends all XYZ channels with the sampled baseline. Scores are target
softmax probabilities, weighted by visibility and summed over masks, then
divided by 4,000 × 0.9. Padding scores are zero. Each job uses the same fixed seed and
reuses the full-resolution masks across frames, shards, splits and layer resets.
The mask bank occupies about 431 MiB on the inference device. Set `--perturbations` to change the number
of masks evaluated together (default 8). Fixed settings live in
`src/interpretability/sanity_config.py`.

Integrated Gradients and RISE share a sampled reference image per frame.
The runner draws one RGB triplet per atom and fixes it across layer resets.
The default histogram is `dataset/rgb_distributions/scrambled.safetensors`
for SCNN and `dataset/rgb_distributions/unscrambled.safetensors` for DCNN.
Use `--rgb-histogram` to select another file and `--baseline-seed` to change
the draws (default 42). Gradient saliency alone needs no histogram.

The runner selects the latest checkpoint by default. Set `--checkpoint`
to use a particular trained model and `--target` to explain a fixed class.

For the SCNN, each layer (`conv1`, `conv2`, `fc1`, `fc2`, `fc3`) is independently reinitialized
from a fresh trained-model copy, including weights and bias.
All three methods (Integrated Gradients, Saliency, RISE) explain the same
original target class throughout. There is no retraining or cumulative reset.
Use a trusted checkpoint matching the selected architecture.

Similarity metrics follow [Adebayo et al., section 2.2 and appendix B](https://arxiv.org/html/1810.03292v3):

| Metric | Comparison |
| --- | --- |
| `spearman_signed` | Rank correlation of signed valid coordinate attributions |
| `spearman_absolute` | Rank correlation of absolute valid coordinate attributions |
| `ssim` | Structural similarity of signed spatial maps, window size 5 |
| `hog_pearson` | Pearson correlation of HOG descriptors, 8x8-pixel cells |

Install the updated dependencies on GPULab before using the same command:

```bash
python -m pip install -r requirements-interpretability.txt
```

Spearman ranks one score per valid atom for RISE and three coordinate
scores per valid atom for the gradient methods. Ties receive average ranks. For the spatial metrics, we sum
signed channels and divide each map by its maximum absolute valid value to keep
values within [-1, 1]. SSIM uses data_range=2 and a uniform 5x5 window. HOG uses
9 orientations, 8x8 cells, 2x2-cell blocks and L2-Hys normalization, without
square-root transformation. Metric settings are saved in `settings.json`.

This adapts the paper's metric families to the MD encoding, rather than exactly
reproducing its ImageNet experiment: rankings exclude padding; SSIM averages
only complete valid windows; HOG retains only complete valid blocks whose
gradient support excludes padding. Incomplete bottom/right HOG cells are dropped.
If no eligible window/block exists, its metric is undefined. Constant vectors
make rank/HOG correlation undefined; SSIM can still be defined for constant maps.
SSIM/HOG measure structure in the encoded atom-order grid, not 3D molecular
geometry. The paper used those metrics for natural ImageNet images. No map
resizing, absolute-value conversion for spatial metrics, or PNG quantization occurs.

Deletion/insertion writes one `shard_XXXX.safetensors` table per source shard
and one AUC summary per run. Each row represents a frame and ranking method.
Read the curves with `src.interpretability.results.load_rows(path)`.
Use `--plot` to plot averages over the saved curve shards.

Use `safetensors.torch.load_file` for maps and
`src.interpretability.results.load_rows(path)` for tables. Text columns are JSON
arrays in the SafeTensors metadata. Undefined scores are NaN. Sample SD uses
`ddof=1` and is descriptive because MD frames may be correlated.

Generate similarity plots later with
`python -m src.interpretability.plot_sanity OUTPUT_DIR`.

Use `--layers conv1 fc3` to select layers. The default layer seed is 42.
Each frame uses one trained reference and one reset per selected layer
(5 for SCNN and 12 for DCNN). RISE is expensive. Always use a new
output directory; a failed run retains partial metrics without a completion marker.
