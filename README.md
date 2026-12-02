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

Use the following command to run the preprocessing pipeline (ensure the `.env` file is set up correctly):
```bash
python3 -m src.interpretability.run_interpretability_all_trajectories 


### API Documentation
- Generate HTML documentation from the `src/` docstrings using Sphinx

**Sphinx Documentation**
The project also supports generating comprehensive documentation using Sphinx. See [`docs/docs_readme.md`](docs/docs_readme.md) for detailed instructions on setting up and building Sphinx documentation.

### Running Experiments
- A convenience script `run_experiment.sh` exists for running typical experiments.
- Many experiments are implemented under `src/experiments/`.
- Example: run the simple CNN experiment (uses the workspace venv or Docker task):

```bash
python3 -m src.experiments.SCNN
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
- Start training: `python3 -m src.experiments.SCNN`
- Test trained model: `python3 -m src.experiments.SCNN_test`
- Run interpretability analysis: `python3 -m src.interpretability.run_interpretability_all_trajectories`



### Environment Setup
- Ensure all necessary source code files are in the `src/` directory and importable.
- The `setup_script.sh` can help automate environment setup.

- Example usage: `cat example_usage.txt`

### Independent SCNN layer sanity checks

See the [function and configuration guide](docs/sanity_checks_functions.md) for
an explanation of every sanity-check function and where to change defaults.

For GPULab's job **Command** field, use the Bash launcher:

```bash
bash /project_antwerp/MD_DL_DPP8-9/run_sanity_checks.sh "output/sanity_training1"
```

The launcher sources `setup_script.sh`, installs missing interpretability
dependencies, and runs all five layers with the default seeds. Set
`checkpoint_path` at the top of `run_sanity_checks.sh` to your trained SCNN;
it currently selects `SCNN/sam_thesis_model/current_best_model_epoch_35.pth`
under `output/models`. Relative output paths
are resolved from the repository root. Use a new output directory.

Run directly from the terminal over every image in every training shard/batch
file; no notebook or PDB manifest is needed:

```bash
python -m src.cli.sanity_check_layers \
  --image-dir /path/to/saved/images \
  --checkpoint /path/to/SCNN/checkpoint.pth \
  --output-dir /path/to/new/sanity_run \
  --split train --seeds 42 43 44 --device cuda
```

Each layer (`conv1`, `conv2`, `fc1`, `fc2`, `fc3`) is independently reinitialized
from a fresh trained-model copy, including weights and bias, for each seed.
All three methods (Integrated Gradients, Saliency, Occlusion) explain the same
original target class throughout. There is no retraining or cumulative reset.
Use a trusted **SCNN** checkpoint; the existing `run_saliency.sh` points to DCNN
and is not the launcher for this experiment.

Similarity metrics follow [Adebayo et al., section 2.2 and appendix B](https://arxiv.org/html/1810.03292v3):

| CSV metric | Comparison |
| --- | --- |
| `spearman_signed` | Rank correlation of signed valid coordinate attributions |
| `spearman_absolute` | Rank correlation of absolute valid coordinate attributions |
| `ssim` | Structural similarity of signed spatial maps, window size 5 |
| `hog_pearson` | Pearson correlation of HOG descriptors, 16x16-pixel cells |

Install the updated dependencies on GPULab before using the same command:

```bash
python -m pip install -r requirements-interpretability.txt
```

Spearman flattens all three valid coordinate channels, using average ranks for
ties; it does not first sum their magnitudes. For the spatial metrics, we sum
signed channels and divide each map by its maximum absolute valid value to keep
values within [-1, 1]. SSIM uses data_range=2 and a uniform 5x5 window. HOG uses
9 orientations, 16x16 cells, 3x3-cell blocks and L2-Hys normalization, without
square-root transformation. Every setting and the scikit-image version are saved.

This adapts the paper's metric families to the MD encoding, rather than exactly
reproducing its ImageNet experiment: rankings exclude padding; SSIM averages
only complete valid windows; HOG retains only complete valid blocks whose
gradient support excludes padding. Incomplete bottom/right HOG cells are dropped.
If no eligible window/block exists, its metric is undefined. Constant vectors
make rank/HOG correlation undefined; SSIM can still be defined for constant maps.
SSIM/HOG measure structure in the encoded atom-order grid, not 3D molecular
geometry. The paper used those metrics for natural ImageNet images. No map
resizing, absolute-value conversion for spatial metrics, or PNG quantization occurs.

Outputs:

- `metrics.csv`: one comparison per sample, layer, seed, and method, with source
  file/row identifiers and prediction diagnostics.
- `summary.csv`: metric mean and sample standard deviation over sample/seed pairs,
  grouped by layer and method.
- `per_seed_summary.csv`: mean and sample standard deviation across samples,
  separately for each seed, layer, and method.
- `seed_means_summary.csv`: mean and sample standard deviation across per-seed
  sample means, showing variation across random initializations.
- `settings.json` and `COMPLETED.json`: configuration and successful completion.

Undefined similarities are blank and counted separately; SD uses `ddof=1` and
is blank below two valid observations. These SDs are descriptive, not standard
errors; MD frames may be correlated. High similarity indicates limited
sensitivity to the randomized layer, without a universal pass/fail threshold.

Use `--layers conv1 fc3` to select layers or `--save-attributions` to retain raw
maps (potentially large). There is no dataset sample limit. With the defaults,
each image requires 16 sets of three attributions: one trained reference and
15 randomized models. Coordinate-wise occlusion is expensive. Always use a new
output directory; a failed run retains partial metrics without a completion marker.
