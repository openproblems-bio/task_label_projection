# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["openproblems-common"]
#
# [tool.uv.sources]
# openproblems-common = { path = "../../common", editable = true }
# ///
"""Run the benchmark on de.NBI, publishing the results to LaminDB.

Launches the `run_benchmark` workflow of the given revision on every dataset in a collection,
by default the latest version of `task_label_projection/datasets/<version>` made by
`scripts/create_resources/collect_datasets.py`. The results are published to
`task_label_projection/runs/run_<timestamp>/`.

Each method and metric is registered as a transform in LaminDB first, so that every run in
`runs.yaml` records which version of the component it used.

Run from the root of the repository:

    uv run scripts/run_benchmark/run_full_denbi.py [--datasets <collection uid>] [--revision ...] [--dry-run]

With `--test`, it runs on the collection `task_label_projection/datasets/test`, made by
`process_datasets.py --test` and `collect_datasets.py --test`. To try out a revision on the test
resources of the component tests, pass the uid of their collection in `_viash.yaml` as `--datasets`.
"""

import lamin_helpers as helpers

helpers.run_benchmark(
  __doc__,
  # the file of a dataset each input of the run_benchmark workflow gets
  inputs={
    "input_train": "train.anndata.zarr",
    "input_test": "test.anndata.zarr",
    "input_solution": "solution.anndata.zarr",
  },
  # the longest file the workflow publishes in a run, see --store_steps
  longest_output="prediction.anndata.zarr",
)
