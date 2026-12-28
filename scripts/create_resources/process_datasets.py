# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["openproblems-common"]
#
# [tool.uv.sources]
# openproblems-common = { path = "../../common", editable = true }
# ///
"""Make the datasets of the task from the common datasets, on de.NBI.

Finds the latest version of every common dataset in the instance and launches the
`process_datasets` workflow of the given revision on each of them, as a run of its own so
LaminDB links each task dataset to the one common dataset it came from. The task datasets are
published to `task_label_projection/datasets/<version>/<id>/`, where the version is `vMAJOR.MINOR` for a
release and `dev` otherwise.

Run from the root of the repository:

    uv run scripts/create_resources/process_datasets.py [--ids ...] [--revision ...] [--dry-run]

With `--test`, it runs on the common test datasets instead and publishes to
`task_label_projection/datasets/test/<id>/`, to rehearse a full run on the staging instance.

Once the runs have finished, group the task datasets in a collection with
`scripts/create_resources/collect_datasets.py`.
"""

import lamin_helpers as helpers

helpers.process_datasets(
  __doc__,
  # the common datasets this task uses, made by https://github.com/openproblems-bio/datasets:
  # the CELLxGENE census datasets, which have cell types annotated across batches,
  # and their test resources in the same format;
  # human_retina_cell_atlas (3.2M cells) is too large for process_dataset and most methods
  common_datasets=r"datasets/scrnaseq/(?P<id>cellxgene_census/(?!human_retina_cell_atlas/).+)/dataset\.anndata\.zarr",
  test_datasets=r"resources_test/datasets/(?P<id>cxg_.+)/dataset\.anndata\.zarr",
  # the file each output of the process_datasets workflow writes
  outputs={
    "output_train": "train.anndata.zarr",
    "output_test": "test.anndata.zarr",
    "output_solution": "solution.anndata.zarr",
  },
)
