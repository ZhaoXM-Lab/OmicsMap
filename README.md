# OmicsMap

Map single-cell molecular profiles to spatial measurements, estimate cell-type
composition, and generate a spatial version of the single-cell modality.

## Install

Use Python 3.10 or newer. From this release directory:

```bash
python -m pip install -e '.[cluster,atac,notebooks]'
python -m jupyter lab
```

The `cluster` extra supplies abundance inference; `atac` supplies GTF-based peak
annotation. CUDA requires a suitable PyTorch build. Select the installed environment
as your notebook kernel. Alternatively, `python -m pip install -r requirements.txt`
installs the same package and tutorial dependencies.

The required packages and their roles are listed below. Installation resolves them
automatically from `pyproject.toml`; they do not need to be installed one by one.

| Group | Packages | Used for |
| --- | --- | --- |
| Core numerical computation | `numpy`, `pandas`, `scipy`, `torch` | Matrices, tables, sparse operations and mapping optimization |
| Omics data and preprocessing | `anndata`, `scanpy` | H5AD files, normalization and feature selection |
| Spatial operations | `squidpy`, `scikit-learn`, `libpysal` | Spatial neighbors, smoothing and Moran spatial weights |
| Progress display | `tqdm` | Training and iteration progress |
| `cluster` extra | `pyro-ppl==1.9.1`, `lightning==2.6.0` | Estimating a new cell-type abundance prior; unnecessary when reusing a prior CSV |
| `atac` extra | `pyranges==0.1.4`, `pyarrow` | GTF-based peak annotation; unnecessary when gene associations are already supplied |
| `notebooks` extra | `jupyterlab`, `ipykernel` | Opening tutorials and running their Python cells |

For mapping with a supplied prior and preannotated features,
`python -m pip install -e .` installs the core dependencies. For the protein tutorial with prior fitting,
use `python -m pip install -e '.[cluster,notebooks]'`. The command above includes
the declared dependencies for either tutorial.
The optional development packages `black` and `build` are not needed to run an
analysis. These declarations are not a fully resolved or validated environment lock.

## Start with a notebook

- [Single-cell ATAC to spatial RNA](tutorials/atacST.ipynb): peak counts, spatial
  RNA, and a gene-activity reference or an existing cell-type prior.
- [Single-cell protein to spatial RNA](tutorials/adtST.ipynb): protein counts with
  gene-symbol feature names, spatial RNA, and optionally an existing prior.

Each notebook explains the inputs, shows each workflow step in its own cell, and
identifies the returned objects and saved files. Edit the paths and common
parameters in Python, then run the cells in order.

| Common parameter   | Purpose                                                                                                                                  |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `expected_cells` | Experimental mean cells per spatial spot. `1` produces one cell-type label per spot; larger values retain continuous abundance scores. |
| `device`         | `"cuda:0"` for GPU or `"cpu"` for CPU.                                                                                               |
| `mapping_epochs` | Mapping training duration; the reference run uses 2,000 epochs. Reducing it can change convergence and results.                          |

Learning rates, losses and modality-specific abundance priors are selected inside
the package. The tutorials do not ask users to reproduce these dictionaries.
Prior estimation retains 30,000 epochs and 1,000 posterior samples. Existing prior
CSVs can be reused to skip this step. Optional PPI and GTF locations are ordinary
path variables beside the input files.

## Inputs and outputs

Supply original count-scale AnnData `.h5ad` matrices. Single-cell data require
unique cell names and `.obs['cell_type']`; spatial RNA requires unique spot names,
gene-symbol feature names, `.obsm['spatial']` and spatial metadata supported by
Squidpy. ATAC mapping requires peak-to-gene associations in `.var['Gene']` or
suitable peak coordinates with a GTF. Protein names must already match gene symbols.
Raw data and reference resources are supplied separately.

The notebooks follow **prior estimation/loading → preprocessing → mapping → cell-type
projection and spatial modality generation → saving**. Outputs are:

- `mapping.h5ad`: cells × spots mapping probabilities and training metadata.
- `spatial_mapped.h5ad`: processed spatial RNA and predicted cell types.
- `cell_type_predictions.csv`: spots × cell-type scores, or one-hot labels when
  `expected_cells=1`; continuous scores are not normalized proportions.
- `spatial_new_modality.h5ad`: spots × all original single-cell features, computed
  as `mapping.X.T @ original_single_cell.X` after aligning cell names.
- `prior/`: prior CSV, abundance model and posterior when a new prior is fitted.

The input scale determines the generated modality's scale. Original counts produce
weighted projected counts, not newly measured spatial counts. Inputs are retained
for full-feature projection before training preprocessing.

## Package and reproducibility

`src/omicsmap/` contains the workflow API, numerical implementations and internal
defaults. `tutorials/` contains the two notebooks. Additional supported task IDs
are `rnaST` (scRNA to spatial RNA), `rnaSP` (scRNA to spatial protein) and `adtSP`
(scProtein to spatial protein); the supplied notebooks cover `atacST` and `adtST`.
Mapping is organized in `model_utils.py` and optimization in `optimizer.py`.
`spatial_compute.py` supplies spatial weights for the ATAC Moran constraint.
`utils.py` provides `one_hot_encoding` and `project_cell_annotations`; their
interfaces are described in [utils_overview.md](docs/utils_overview.md).
`projection.py` provides full-feature spatial modality generation.

Keep inputs, resources, dependencies, devices and seeds consistent between runs.
The workflow retains seed 2 and the original `random_state=None` mapping behavior.
Global seeds do not control NumPy `default_rng` in batching/resampling; explicitly
pass `mapping_kwargs={"random_state": 2}` to `run_mapping` if those branches need a
fixed seed, and record the choice. The PPI kernel is not passed into the optimizer
by default; PPI can still affect feature expansion during preprocessing.

## Acknowledgements

Portions of OmicsMap's spatial mapping and cell-type
abundance estimation code were adapted from
[Tangram](https://github.com/broadinstitute/Tangram)
(BSD-3-Clause) and
[cell2location](https://github.com/BayraktarLab/cell2location)
(Apache-2.0), respectively.

We thank the original developers for making their
source code publicly available.

The notebooks are templates for user-supplied datasets and contain no saved
execution outputs. Run them with your own inputs and retain the selected package
versions alongside the results for reproducibility.
