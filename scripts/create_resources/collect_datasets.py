# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["openproblems-common"]
#
# [tool.uv.sources]
# openproblems-common = { path = "../../common", editable = true }
# ///
"""Group the task datasets made by `process_datasets.py` in a collection.

Takes the latest version of every task dataset under `task_label_projection/datasets/<version>/`, where
the version is that of the given revision (`vMAJOR.MINOR` for a release, `dev` otherwise, `test`
with `--test`), and stores them as the collection `task_label_projection/datasets/<version>`. A dataset
that misses one of its files, e.g. because its run failed, is left out.
`scripts/run_benchmark/run_full_denbi.py` runs on this collection.

Run from the root of the repository, once the runs of `process_datasets.py` have finished:

    uv run scripts/create_resources/collect_datasets.py [--revision ...] [--test] [--dry-run]
"""

import lamin_helpers as helpers

helpers.collect_datasets(
  __doc__,
  # the files that make up a task dataset
  files=["train.anndata.zarr", "test.anndata.zarr", "solution.anndata.zarr"],
)
