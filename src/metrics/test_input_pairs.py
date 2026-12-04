"""Check metric input-pair validity through each generated executable."""

import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
meta = {"resources_dir": ".", "executable": "target/executable/metrics/accuracy/accuracy"}
## VIASH END

fixtures = Path(meta["resources_dir"]) / "resources_test/task_label_projection/cxg_immune_cell_atlas"
solution = ad.read_h5ad(fixtures / "solution.h5ad")[:4].copy()
prediction = ad.read_h5ad(fixtures / "prediction.h5ad")[:4].copy()
assert solution.obs_names.equals(prediction.obs_names)
# Fixed categorical labels keep these checks independent of label-encoding PRs.
# TP/FP/FN are (2, 0, 1) for A and (1, 1, 0) for B.
solution.obs["label"] = pd.Categorical(["A", "A", "A", "B"])
prediction.obs["label_pred"] = pd.Categorical(["A", "A", "B", "B"])
expected = {"accuracy": 3 / 4, "f1_macro": 11 / 15, "f1_micro": 3 / 4, "f1_weighted": 23 / 30}


def invoke(root, name, truth=solution, guesses=prediction, error=None):
    directory = root / name
    directory.mkdir()
    sol, pred, output = (directory / name for name in ("solution.h5ad", "prediction.h5ad", "score.h5ad"))
    truth.write_h5ad(sol)
    guesses.write_h5ad(pred)
    print(f">> Metric input-pair case: {name}", flush=True)
    run = subprocess.run(
        [meta["executable"], "--input_solution", str(sol), "--input_prediction", str(pred), "--output", str(output)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if error is not None:
        assert run.returncode != 0 and error in run.stdout, run.stdout
        assert not output.exists(), "Invalid pair wrote a score file"
        return
    assert run.returncode == 0, run.stdout
    result = ad.read_h5ad(output).uns
    ids = np.atleast_1d(result["metric_ids"]).tolist()
    expected_ids = {"accuracy"} if Path(meta["executable"]).name == "accuracy" else set(expected) - {"accuracy"}
    assert set(ids) == expected_ids and len(ids) == len(expected_ids)
    np.testing.assert_allclose(np.atleast_1d(result["metric_values"]), [expected[key] for key in ids], rtol=0, atol=1e-12)
    for key in ("dataset_id", "normalization_id"):
        assert result[key] == truth.uns[key] == guesses.uns[key]
    assert result["method_id"] == guesses.uns["method_id"]


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    invoke(root, "valid")

    duplicate_solution, duplicate_prediction = solution.copy(), prediction.copy()
    names = solution.obs_names.tolist()
    names[0] = names[3] = "duplicate"
    duplicate_solution.obs_names = names
    duplicate_prediction.obs_names = names
    invoke(root, "duplicate-both", truth=duplicate_solution, guesses=duplicate_prediction,
           error="obs_names not unique in solution input")
    invoke(root, "duplicate-solution", truth=duplicate_solution, error="obs_names not unique in solution input")
    invoke(root, "duplicate-prediction", guesses=duplicate_prediction, error="obs_names not unique in prediction input")
    # Swapping these rows leaves the repeated ID sequence unchanged, but changes
    # which predictions are compared with the ground truth if duplicates pass.
    invoke(root, "duplicate-swapped", truth=duplicate_solution, guesses=duplicate_prediction[[3, 1, 2, 0]].copy(),
           error="obs_names not unique in solution input")

    empty_solution, empty_prediction = solution[:0].copy(), prediction[:0].copy()
    invoke(root, "empty-solution", truth=empty_solution, error="solution input must contain at least one cell")
    invoke(root, "empty-prediction", guesses=empty_prediction, error="prediction input must contain at least one cell")
    invoke(root, "empty-both", truth=empty_solution, guesses=empty_prediction,
           error="solution input must contain at least one cell")
    mismatch = "obs_names not the same in prediction and solution inputs"
    invoke(root, "reordered", guesses=prediction[::-1].copy(), error=mismatch)
    invoke(root, "unequal-length", guesses=prediction[:3].copy(), error=mismatch)

    for key in ("dataset_id", "normalization_id"):
        different = prediction.copy()
        different.uns[key] = "different_from_solution"
        invoke(root, f"mismatched-{key}", guesses=different, error=f"{key} not the same")
        for side, data in (("solution", solution), ("prediction", prediction)):
            missing = data.copy()
            del missing.uns[key]
            args = {"truth" if side == "solution" else "guesses": missing}
            invoke(root, f"missing-{side}-{key}", **args, error=f"Missing required {key} in {side} .uns")

print(">> Metric input-pair validity checks passed")
