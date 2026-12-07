"""Check explicit and omitted seeds without relying on random runs differing."""

import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
meta = {
    "executable": "target/executable/control_methods/random_labels/random_labels",
    "resources_dir": "src/control_methods/random_labels",
}
## VIASH END


def fixture(n, batch):
    counts = np.ones((n, 2), dtype=np.int32)
    return ad.AnnData(
        obs=pd.DataFrame({"batch": pd.Categorical([batch] * n)}, index=[f"{batch}_{i}" for i in range(n)]),
        var=pd.DataFrame({"feature_id": ["g0", "g1"], "feature_name": ["G0", "G1"],
                          "hvg": [True, True], "hvg_score": [2., 1.]}, index=["g0", "g1"]),
        layers={"counts": counts, "normalized": counts.astype(float)},
        obsm={"X_pca": np.arange(n * 2, dtype=float).reshape(n, 2)},
        uns={"dataset_id": "random_seed_regression", "normalization_id": "synthetic", "dataset_organism": "synthetic"},
    )


def check_output(path, query, expected=None):
    output = ad.read_h5ad(path)
    assert output.obs_names.equals(query.obs_names)
    assert set(output.obs["label_pred"]).issubset({"A", "B"})
    if expected is not None:
        assert output.obs["label_pred"].tolist() == expected.tolist()
    assert output.uns["method_id"] == "random_labels"
    for key in ("dataset_id", "normalization_id"):
        assert output.uns[key] == query.uns[key]


def check_state(actual, expected):
    assert actual[0] == expected[0]
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2:] == expected[2:]


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    train, query = fixture(8, "train"), fixture(32, "query")
    train.obs["label"] = pd.Categorical(["A"] * 6 + ["B"] * 2, categories=["A", "B", "UNUSED"])
    solution = query.copy()
    # These labels deliberately disagree with the training distribution. The
    # negative control must not use the solution, even though its API provides it.
    solution.obs["label"] = pd.Categorical(["solution_only"] * query.n_obs)
    solution.uns.update({"dataset_name": "Synthetic seed regression", "dataset_summary": "Software test only",
                         "dataset_description": "Nonuniform training labels and unrelated solution labels."})
    for name, data in (("train", train), ("test", query), ("solution", solution)):
        data.write_h5ad(root / f"{name}.h5ad")
    par = {"input_train": str(root / "train.h5ad"), "input_test": str(root / "test.h5ad"),
           "input_solution": str(root / "solution.h5ad"), "output": str(root / "prediction.h5ad")}
    population, probabilities = ["A", "B", "UNUSED"], [0.75, 0.25, 0.0]

    source_path = Path(meta["resources_dir"]) / "random_labels_script.py"
    before, marker, remainder = source_path.read_text().partition("## VIASH START")
    assert marker
    _, marker, after = remainder.partition("## VIASH END")
    assert marker
    code = compile(before + after, str(source_path), "exec")
    # Controlled incoming states establish omitted-seed compatibility and catch
    # seed zero deterministically. Seeded runs must leave the global RNG alone.
    for seed in (0, 123, None):
        for ambient in (1, 2):
            print(f">> Controlled case: seed={seed}, ambient={ambient}", flush=True)
            expected_rng = np.random.RandomState(ambient if seed is None else seed)
            expected = expected_rng.choice(population, size=query.n_obs, replace=True, p=probabilities)
            np.random.seed(ambient)
            expected_state = expected_rng.get_state() if seed is None else np.random.get_state()
            with patch("anndata.read_h5ad", wraps=ad.read_h5ad) as reads:
                exec(code, {"par": {**par, "seed": seed}, "meta": {"name": "random_labels"}})
            assert [str(call.args[0]) for call in reads.call_args_list] == [par["input_train"], par["input_test"]]
            check_state(np.random.get_state(), expected_state)
            check_output(par["output"], query, expected)

    command = [meta["executable"]]
    for key, value in par.items():
        command.extend(["--" + key, value])
    for seed in (0, 123, 4294967295):
        expected = np.random.RandomState(seed).choice(population, size=query.n_obs, replace=True, p=probabilities)
        for repeat in range(2 if seed in (0, 123) else 1):
            print(f">> Independent CLI case: seed={seed}, repeat={repeat}", flush=True)
            subprocess.run(command + ["--seed", str(seed)], check=True)
            check_output(par["output"], query, expected)
    print(">> Independent CLI case: omitted seed", flush=True)
    subprocess.run(command, check=True)
    check_output(par["output"], query)
    for seed in (-1, 4294967296):
        output = root / f"invalid_{seed}.h5ad"
        invalid_command = command.copy()
        invalid_command[invalid_command.index("--output") + 1] = str(output)
        run = subprocess.run(invalid_command + ["--seed", str(seed)], text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert run.returncode != 0, run.stdout
        assert not output.exists(), "Invalid seed wrote a prediction file"

print(">> Random-label seed checks passed")
