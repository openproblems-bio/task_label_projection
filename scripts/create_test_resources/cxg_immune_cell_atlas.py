# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["openproblems-common"]
#
# [tool.uv.sources]
# openproblems-common = { path = "../../common", editable = true }
# ///
"""Test resources: immune cell atlas.

Runs one component of every step of the benchmark on the common test dataset, so that each
component can be tested on the input it gets in the workflow: the data processor, one method
and one metric. The outputs are an example of every file format in `src/api`.

Run from the root of the repository, which needs Docker, Viash and write access to the
LaminDB instance in `.lamin/current_instance`:

    uv run scripts/create_test_resources/cxg_immune_cell_atlas.py

The outputs are stored as one collection, whose uri is printed at the end. The collection
gets a new version when the outputs change; pin that version in `info.test_resources` of
`_viash.yaml`.

With `--local`, the outputs are put in `resources_test/` instead, where
`scripts/sync_resources.sh` would put them, and nothing is written to LaminDB.
"""

import tempfile
from pathlib import Path

import lamin_helpers as helpers

helpers.start_test_resources(__file__, __doc__)

# the common test dataset, the version in `info.test_resources` of `_viash.yaml`
dataset = helpers.test_resource("resources_test/common/cxg_immune_cell_atlas/dataset.anndata.zarr")

output_dir = Path(tempfile.mkdtemp()) / "cxg_immune_cell_atlas"

# process dataset, with a seed so that rerunning this script gives the same split
helpers.viash_run(
  "data_processors/process_dataset",
  input=dataset,
  seed=123,
  output_train=output_dir / "train.anndata.zarr",
  output_test=output_dir / "test.anndata.zarr",
  output_solution=output_dir / "solution.anndata.zarr",
)

# run one method
helpers.viash_run(
  "methods/knn",
  input_train=output_dir / "train.anndata.zarr",
  input_test=output_dir / "test.anndata.zarr",
  output=output_dir / "prediction.anndata.zarr",
)

# run one metric
helpers.viash_run(
  "metrics/accuracy",
  input_prediction=output_dir / "prediction.anndata.zarr",
  input_solution=output_dir / "solution.anndata.zarr",
  output=output_dir / "score.json",
)

# store every output as an artifact, in one collection
helpers.store_test_resources(
  output_dir,
  ["train.anndata.zarr", "test.anndata.zarr", "solution.anndata.zarr", "prediction.anndata.zarr", "score.json"],
  key=f"resources_test/{helpers.TASK}/cxg_immune_cell_atlas",
  description="Immune cell atlas (CELLxGENE), split into train and test batches, with one prediction and score",
)

helpers.finish_test_resources()
