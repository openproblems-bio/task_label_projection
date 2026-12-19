import sys
import random
import anndata as ad
import openproblems

## VIASH START
par = {
    'input': 'resources_test/common/cxg_immune_cell_atlas/dataset.anndata.zarr',
    'method': 'batch',
    'seed': None,
    'obs_batch': 'batch',
    'obs_label': 'cell_type',
    'output_train': 'train.anndata.zarr',
    'output_test': 'test.anndata.zarr',
    'output_solution': 'solution.anndata.zarr'
}
meta = {
    'resources_dir': 'target/executable/data_processors/process_dataset',
    'config': 'target/executable/data_processors/process_dataset/.config.vsh.yaml'
}
## VIASH END

# import helper functions
sys.path.append(meta['resources_dir'])
from subset_h5ad_by_format import subset_h5ad_by_format

# set seed if need be
if par["seed"] is not None:
    print(f">> Setting seed to {par['seed']}")
    random.seed(par["seed"])

print(">> Load data", flush=True)
adata = ad.read_zarr(par["input"])
print("input:", adata)

print(">> Load config", flush=True)
config = openproblems.project.read_viash_config(meta["config"])

print(">> Selecting test batch(es)", flush=True)
assert par["obs_batch"] in adata.obs.columns, f"Batch column {par['obs_batch']} not found in data"
batch_info = adata.obs[par["obs_batch"]]
num_missing = int(batch_info.isna().sum())
if num_missing:
    raise ValueError(f"Batch column '{par['obs_batch']}' contains {num_missing} missing values")
# Keep categorical order, but do not sample levels with no cells. Plain string
# columns acquire pandas' lexicographically sorted category order.
batch_categories = list(batch_info.astype("category").cat.remove_unused_categories().cat.categories)
print("Batches found: ", batch_categories)

num_test_batches = par["num_test_batches"]
if not 1 <= num_test_batches < len(batch_categories):
    raise ValueError(
        f"num_test_batches must be at least 1 and smaller than the number of observed batches "
        f"({len(batch_categories)}); got {num_test_batches}"
    )

test_batches = random.sample(batch_categories, num_test_batches)
is_test = [ x in test_batches for x in batch_info ]
print("Selected test batches: ", test_batches)

# subset the different adatas
print(">> Figuring which data needs to be copied to which output file", flush=True)
# use par arguments to look for label and batch value in different slots
field_rename_dict = {
    "obs": {
        "label": par["obs_label"],
        "batch": par["obs_batch"],
    }
}

print(">> Creating train data", flush=True)
output_train = subset_h5ad_by_format(
    adata[[not x for x in is_test]], 
    config,
    "output_train",
    field_rename_dict
)

print(">> Creating test data", flush=True)
output_test = subset_h5ad_by_format(
    adata[is_test],
    config,
    "output_test",
    field_rename_dict
)

print(">> Creating solution data", flush=True)
output_solution = subset_h5ad_by_format(
    adata[is_test],
    config,
    "output_solution",
    field_rename_dict
)

print(">> Writing data", flush=True)
output_train.write_zarr(par["output_train"])
output_test.write_zarr(par["output_test"])
output_solution.write_zarr(par["output_solution"])
