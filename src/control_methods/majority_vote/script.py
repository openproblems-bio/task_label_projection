import anndata as ad
import pandas as pd
import zarr

## VIASH START
par = {
    'input_train': 'resources_test/task_label_projection/cxg_immune_cell_atlas/train.anndata.zarr',
    'input_test': 'resources_test/task_label_projection/cxg_immune_cell_atlas/test.anndata.zarr',
    'output': 'output.anndata.zarr'
}
meta = {
    'name': 'foo'
}
## VIASH END

print("Load data", flush=True)
# read only the slots this method uses instead of the whole files with
# ad.read_zarr(): the expression data of a large dataset takes a lot of memory
input_train = zarr.open_group(par['input_train'], mode='r')
input_test = zarr.open_group(par['input_test'], mode='r')
obs_train = ad.io.read_elem(input_train['obs'])
obs_test = ad.io.read_elem(input_test['obs'])
uns_test = ad.io.read_elem(input_test['uns'])

print("Compute majority vote", flush=True)
label_pred = obs_train.label.value_counts().index[0]

print("Create output data", flush=True)
output = ad.AnnData(
    obs=pd.DataFrame(
        { 'label_pred': label_pred },
        index=obs_test.index
    ),
    uns={
        'method_id': meta['name'],
        "dataset_id": uns_test["dataset_id"],
        "normalization_id": uns_test["normalization_id"]
    }
)

print("Write output data", flush=True)
output.write_zarr(par['output'])
