# Annotation utilities

`utils.py` provides cell-type encoding and spatial annotation projection for the
mapping workflows.

| Function | Input | Output and role |
| --- | --- | --- |
| `one_hot_encoding` | A pandas Series of cell-type labels; optional `keep_aggregate=False` | Returns a DataFrame with one indicator column per cell type. Mapping uses it to encode the cell-type prior and annotation projection uses it to encode reference labels. |
| `project_cell_annotations` | A cells × spots mapping AnnData, a spatial AnnData, and the reference annotation column (default `cell_type`) | Writes a spots × cell types DataFrame to the spatial object's `.obsm['omicsmap_ct_pred']`; returns `None`. |

`project_cell_annotations` aligns spot identifiers with the spatial object. If
`expected_cells=1`, predictions contain exactly one selected cell type per spot;
otherwise they retain continuous abundance scores. When omitted, `expected_cells`
is read from the mapping's `.uns`. Continuous scores are not automatically
normalized into proportions.

```python
from omicsmap import one_hot_encoding, project_cell_annotations

encoded = one_hot_encoding(single_cell.obs["cell_type"])
project_cell_annotations(mapping, spatial, annotation="cell_type")
predictions = spatial.obsm["omicsmap_ct_pred"]
```

Full-feature spatial modality generation uses `generate_spatial_modality` in
`projection.py`. It projects all reference features onto spatial observations.

## Spatial weights

`model_utils.map_cells_to_space` calls `spatial_compute.spatial_weights` when
`lambda_moran > 0`. ATAC defaults set `lambda_moran=1`. This builds the spatial
weight matrix
used by the Moran penalty; `libpysal` and `scikit-learn` are required by this path.
