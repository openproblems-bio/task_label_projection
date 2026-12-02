"""Check both label encodings through each metric's generated executable."""

import itertools
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

## VIASH START
meta = {"resources_dir": ".", "executable": "target/executable/metrics/accuracy/accuracy"}
## VIASH END

fixtures = Path(meta["resources_dir"]) / "resources_test/task_label_projection/cxg_immune_cell_atlas"
solution = ad.read_h5ad(fixtures / "solution.h5ad")[:4].copy()
prediction = ad.read_h5ad(fixtures / "prediction.h5ad")[:4].copy()
assert solution.obs_names.equals(prediction.obs_names)

# One of four correct. Five observed classes, including one predicted-only class.
# Each column has four different strings, so AnnData's default writer preserves
# its plain string representation when we do not request a categorical column.
truth = ["nan", "T", "NK", "Mono"]
guesses = ["nan", "NK", "T", "novel"]
expected = {"accuracy": 0.25, "f1_macro": 0.2, "f1_micro": 0.25, "f1_weighted": 0.25}


def column(values, categorical):
    if categorical:
        return pd.Categorical(values, categories=["unused", *reversed(values)])
    return values


def invoke(directory, candidate=prediction, error=None, encodings=None):
    directory.mkdir()
    sol = directory / "solution.h5ad"
    pred = directory / "prediction.h5ad"
    output = directory / "score.h5ad"
    solution.write_h5ad(sol)
    candidate.write_h5ad(pred)
    if encodings is not None:
        for path, key, categorical in ((sol, "label", encodings[0]), (pred, "label_pred", encodings[1])):
            with h5py.File(path) as handle:
                expected_type = "categorical" if categorical else "string-array"
                assert handle[f"obs/{key}"].attrs["encoding-type"] == expected_type
    run = subprocess.run(
        [meta["executable"], "--input_solution", sol, "--input_prediction", pred, "--output", output],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if error is not None:
        assert run.returncode != 0 and error in run.stdout, run.stdout
        assert not output.exists()
        return
    assert run.returncode == 0, run.stdout
    result = ad.read_h5ad(output).uns
    metric_ids = np.atleast_1d(result["metric_ids"]).tolist()
    metric_values = np.atleast_1d(result["metric_values"])
    expected_ids = {"accuracy"} if Path(meta["executable"]).name == "accuracy" else set(expected) - {"accuracy"}
    assert set(metric_ids) == expected_ids and len(metric_ids) == len(expected_ids)
    np.testing.assert_allclose(metric_values, [expected[key] for key in metric_ids], rtol=0, atol=1e-12)


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    for sol_cat, pred_cat in itertools.product((True, False), repeat=2):
        solution.obs["label"] = column(truth, sol_cat)
        prediction.obs["label_pred"] = column(guesses, pred_cat)
        invoke(root / f"encodings-{sol_cat}-{pred_cat}", encodings=(sol_cat, pred_cat))

    invoke(root / "reordered", prediction[::-1].copy(), error="obs_names not the same")
    for data, key, values in ((solution, "label", truth), (prediction, "label_pred", guesses)):
        data.obs[key] = column(values, True)
        data.obs.loc[data.obs_names[-1], key] = None
        invoke(root / f"missing-{key}", error="Missing labels")
        data.obs[key] = values
