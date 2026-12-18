import json
from sklearn.metrics import f1_score
import sklearn.preprocessing
import anndata as ad
import zarr

## VIASH START
par = {
    'input_prediction': 'resources_test/task_label_projection/cxg_immune_cell_atlas/prediction.anndata.zarr',
    'input_solution': 'resources_test/task_label_projection/cxg_immune_cell_atlas/solution.anndata.zarr',
    'average': 'weighted',
    'output': 'output.json'
}
meta = {
    'name': 'f1'
}
## VIASH END

print("Load data", flush=True)
# read only the slots this metric uses instead of the whole files with
# ad.read_zarr(): the expression data of a large dataset takes a lot of memory
input_prediction = zarr.open_group(par['input_prediction'], mode='r')
input_solution = zarr.open_group(par['input_solution'], mode='r')
obs_prediction = ad.io.read_elem(input_prediction['obs'])
uns_prediction = ad.io.read_elem(input_prediction['uns'])
obs_solution = ad.io.read_elem(input_solution['obs'])
uns_solution = ad.io.read_elem(input_solution['uns'])

assert (obs_prediction.index == obs_solution.index).all(), "obs_names not the same in prediction and solution inputs"

print("Encode labels", flush=True)
cats = list(obs_solution["label"].dtype.categories) + list(obs_prediction["label_pred"].dtype.categories)
encoder = sklearn.preprocessing.LabelEncoder().fit(cats)
obs_solution["label"] = encoder.transform(obs_solution["label"])
obs_prediction["label_pred"] = encoder.transform(obs_prediction["label_pred"])

print("Compute F1 score", flush=True)
metric_type = [ "macro", "micro", "weighted" ]
metric_id = [ "f1_" + x for x in metric_type]
metric_value = [ float(f1_score(
        obs_solution["label"],
        obs_prediction["label_pred"],
        average=x
    )) for x in metric_type ]

print("Write output data", flush=True)
output = {
    "dataset_id": uns_solution["dataset_id"],
    "normalization_id": uns_solution["normalization_id"],
    "method_id": uns_prediction["method_id"],
    "metric_ids": metric_id,
    "metric_values": metric_value
}
with open(par['output'], 'w') as f:
    json.dump(output, f, indent=2)
