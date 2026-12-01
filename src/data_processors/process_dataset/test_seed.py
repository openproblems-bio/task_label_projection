"""Check split seeding through the processor and its generated executable."""

import random
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import call, patch

import anndata as ad
import numpy as np
import openproblems
import pandas as pd

## VIASH START
meta = {
    "executable": "target/executable/data_processors/process_dataset/process_dataset",
    "config": "target/executable/data_processors/process_dataset/.config.vsh.yaml",
    "resources_dir": "src/data_processors/process_dataset",
}
## VIASH END


def make_fixture(path):
    # Deliberately non-alphabetical: the processor samples categorical order.
    batches = ["batch_f", "batch_b", "batch_h", "batch_d",
               "batch_a", "batch_g", "batch_c", "batch_e"]
    counts = np.arange(48, dtype=np.int32).reshape(16, 3)
    data = ad.AnnData(
        obs=pd.DataFrame(
            {
                "batch": pd.Categorical(np.repeat(batches, 2), categories=batches),
                "cell_type": pd.Categorical(["type_a", "type_b"] * 8),
            },
            index=[f"cell_{i}" for i in range(16)],
        ),
        var=pd.DataFrame(
            {
                "feature_id": ["gene_0", "gene_1", "gene_2"],
                "feature_name": ["Gene 0", "Gene 1", "Gene 2"],
                "hvg": [True, True, False],
                "hvg_score": [3.0, 2.0, 1.0],
            },
            index=["gene_0", "gene_1", "gene_2"],
        ),
        layers={"counts": counts, "normalized": counts.astype(float)},
        obsm={"X_pca": np.arange(32, dtype=float).reshape(16, 2)},
        uns={
            "dataset_id": "seed_regression",
            "dataset_name": "Synthetic seed regression fixture",
            "dataset_url": "https://github.com/openproblems-bio/task_label_projection",
            "dataset_reference": "Synthetic software test; no biological data.",
            "dataset_summary": "Eight categorical batches with two cells each.",
            "dataset_description": "Checks split membership and seed semantics only.",
            "dataset_organism": "synthetic",
            "normalization_id": "synthetic",
        },
    )
    data.write_h5ad(path)
    return data, batches


def check_outputs(par, data, expected_batches=None):
    train = ad.read_h5ad(par["output_train"])
    test = ad.read_h5ad(par["output_test"])
    solution = ad.read_h5ad(par["output_solution"])
    assert train.n_obs == 12 and test.n_obs == solution.n_obs == 4
    assert set(train.obs_names).isdisjoint(test.obs_names)
    assert set(train.obs_names) | set(test.obs_names) == set(data.obs_names)
    assert set(train.obs["batch"]).isdisjoint(test.obs["batch"])
    assert test.obs_names.equals(solution.obs_names)
    assert "label" not in test.obs and "cell_type" not in test.obs
    assert solution.obs["label"].astype(str).tolist() == (
        data.obs.loc[test.obs_names, "cell_type"].astype(str).tolist()
    )
    if expected_batches is not None:
        expected_test = data.obs_names[data.obs["batch"].isin(expected_batches)]
        expected_train = data.obs_names[~data.obs["batch"].isin(expected_batches)]
        assert test.obs_names.equals(expected_test)
        assert train.obs_names.equals(expected_train)
    return test.obs_names.tolist()


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    input_path = tmp / "input.h5ad"
    data, batches = make_fixture(input_path)
    par = {
        "input": str(input_path),
        "obs_batch": "batch",
        "obs_label": "cell_type",
        "num_test_batches": 2,
        "output_train": str(tmp / "train.h5ad"),
        "output_test": str(tmp / "test.h5ad"),
        "output_solution": str(tmp / "solution.h5ad"),
    }

    # Execute the full processor with the same parameter block replacement that
    # Viash performs. This lets us control the incoming RNG state, so the old
    # seed-zero bug fails deterministically, even if an unseeded draw happens to
    # select the expected batches. No data loading or splitting code is mocked.
    source_path = Path(meta["resources_dir"]) / "process_dataset_script.py"
    source = source_path.read_text()
    before, marker, remainder = source.partition("## VIASH START")
    assert marker, "Missing Viash parameter block start"
    _, marker, after = remainder.partition("## VIASH END")
    assert marker, "Missing Viash parameter block end"
    processor = compile(before + after, str(source_path), "exec")
    processor_meta = {
        "config": meta["config"],
        "resources_dir": str(Path(meta["executable"]).parent),
    }
    for seed in (0, 123, None):
        for ambient_seed in (1, 2):
            print(f">> Controlled processor case: seed={seed}, ambient={ambient_seed}")
            random.seed(ambient_seed)
            expected_seed = ambient_seed if seed is None else seed
            expected_batches = random.Random(expected_seed).sample(batches, 2)
            with patch("random.seed", wraps=random.seed) as seed_calls:
                exec(processor, {"par": {**par, "seed": seed}, "meta": processor_meta})
            assert seed_calls.call_args_list == ([] if seed is None else [call(seed)])
            check_outputs(par, data, expected_batches)

    # Exercise the real generated CLI in separate processes, including passing
    # integer zero and omitting the optional argument. The controlled cases
    # above establish unseeded semantics; no test relies on two random draws
    # differing by chance.
    command = [meta["executable"]]
    for name, value in par.items():
        command.extend(["--" + name, str(value)])
    for seed in (0, 123):
        expected_batches = random.Random(seed).sample(batches, 2)
        for _ in range(2):
            print(f">> Independent executable case: seed={seed}")
            subprocess.run(command + ["--seed", str(seed)], check=True)
            check_outputs(par, data, expected_batches)
    print(">> Independent executable case: omitted seed")
    subprocess.run(command, check=True)
    check_outputs(par, data)

print(">> Seed and split regression checks passed")
