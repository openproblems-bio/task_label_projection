# task_label_projection 3.0.0

Follows version 2.0.1 of the [task template](https://github.com/openproblems-bio/task_template): from S3 and h5ad files to LaminDB and AnnData zarr stores (openproblems-bio/task_template#30).

## BREAKING CHANGES

* All datasets, solutions and predictions are AnnData zarr stores (`*.anndata.zarr`) instead of h5ad files, and the metrics write their scores to a json file. Control methods and metrics only read `obs` and `uns` (PR #53, #54).

* The test resources are stored in LaminDB instead of S3: the common test dataset `cxg_immune_cell_atlas` from `openproblems-bio/openproblems`, and the task's own, made by `scripts/create_test_resources/cxg_immune_cell_atlas.py` from the release candidate `v3.0.0-rc1`, also from `openproblems-bio/openproblems` (PR #53, #68).

* `run_benchmark`: write the results to one `--output_results` directory, with a `runs.yaml` that lists every run that was attempted, instead of five separate yaml outputs, and publish a `report/` next to it. Added `--component_uids`, `--store_steps` and `--metrics_include`/`--metrics_exclude` (PR #55).

* Replaced the S3, Seqera Cloud and de.NBI shell scripts in `scripts/create_datasets`, `scripts/run_benchmark` and `scripts/sync_*.sh` with the uv scripts `scripts/create_resources/process_datasets.py`, `scripts/create_resources/collect_datasets.py` and `scripts/run_benchmark/run_full_denbi.py`, which run on de.NBI and publish to LaminDB. The datasets are the CELLxGENE census datasets in `datasets/scrnaseq/cellxgene_census/`, as before (PR #55).

* Removed `src/workflows/run_benchmark/test.sh`, which read `state.yaml` files that nothing makes anymore; `scripts/run_benchmark/run_test_local.sh` runs the workflow on the test resources (PR #55).

## MINOR CHANGES

* `scripts/create_resources/process_datasets.py`: leave out the common dataset `cellxgene_census/human_retina_cell_atlas`. With 3,177,310 cells and 8.25 billion non-zero values in each of its two layers, `process_dataset` runs out of memory on it at 300 GB, and most methods would run out of memory on its training data (PR #66).

* `geneformer`, `scprint`: take their models from LaminDB instead of Hugging Face, which rate limits the de.NBI cluster. `scripts/create_resources/upload_models.py` stores the files of each model as a folder under `models/<method>`, which `run_benchmark` passes as the new argument `--model_dir`. Without it, the methods still download from Hugging Face (PR #57, #58).

* `run_benchmark`: take the models of `scgpt_finetuned`, `scgpt_zeroshot` (scGPT_human, Google Drive), `scimilarity`, `scimilarity_knn` (SCimilarity v1.1, Zenodo) and `uce` (the 33-layer model, figshare) from LaminDB instead of copies on S3 whose origin was not recorded. `scripts/create_resources/upload_models.py` downloads them from where their authors publish them and checks them against the md5 that the source publishes, or that the files had when checked. The files are the same as the S3 copies, so the results don't change. `scimilarity` and `scimilarity_knn` recognise the archive by its content instead of by a `.tar.gz` suffix, as nf-lamin stages an artifact under its uid (PR #59, #61, #62).

* Update `common` to the commit of task_template 2.0.0, `openproblems` to v2.2.0 instead of `build/main`, and the GitHub Actions to v7 (PR #52).

* Update `common` to openproblems-bio/common_resources@4845815. On de.NBI, runs of a branch pull its images again instead of reusing ones a worker has cached under the same tag, pass `HF_TOKEN` to the methods when the Seqera workspace has that secret (common_resources#53), and give the process that publishes files 16 GB instead of a whole node (common_resources#55). It also brings `info.lamin_space` (common_resources#52), which this task doesn't set, and launching a single component (common_resources#54).

* `geneformer`: install the package and download the model files from the same commit of `ctheodoris/Geneformer` (`1f7fbae4`), the one whose model files are stored in LaminDB, instead of from its main branch. The settings of each model are in a table, as in openproblems-bio/task_batch_integration#131.

* `src/api`: describe the `dataset_*` fields of the common datasets, the training and test data and the solution as the common datasets of `openproblems-bio/datasets` v0.2.1 do: `dataset_url` is required, `dataset_reference` is a list of DOIs or BibTeX entries and `dataset_organism` is the name of the organism, such as `Homo sapiens` (task_template 2.0.1, PR #56).

## BUG FIXES

* `scimilarity`, `scimilarity_knn`: sum the counts of duplicate gene symbols before aligning the genes to the model instead of after. Every human common dataset in LaminDB has a few symbols that are shared by several genes (e.g. `MATR3`), on which `scimilarity.utils.align_dataset()` failed with `InvalidIndexError`. On data without duplicate symbols, the results are the same as before (PR #67).

* `geneformer`, `scgpt_finetuned`, `scgpt_zeroshot`, `scimilarity`, `scimilarity_knn`, `scprint`, `uce`: compare `dataset_organism` with the labels of the LaminDB common datasets (`Homo sapiens`, `Mus musculus`) instead of `homo_sapiens` and `mus_musculus`, which made them non-applicable on every dataset (PR #54).

* `singler`, `seurat_transferdata`: write the prediction with Python anndata, as `anndataR::write_zarr()` writes the strings in `uns` so that Python reads them back as `"['singler']"` (scverse/anndataR#608) (PR #54).

* `scprint`: update to scPRINT 2.3.8 (lamindb 2, anndata 0.12, zarr 3). scPRINT 2.3.5 depends on lamindb 1.0.4, which pins zarr 2, so it could not read the zarr inputs (PR #54).

* `scgpt_finetuned`: subset the test genes with their own vocabulary mask instead of that of the already subset training data, which failed as soon as a gene was not in scGPT's vocabulary (PR #54).

* `scgpt_finetuned`: bin and tokenise the expression of each cell from the sparse matrix instead of making the whole matrix dense, which ran out of host memory on `immune_cell_atlas`. The tokens are the same as before. Run with `veryhightime`, as fine-tuning on `gtex_v9` takes about 10 hours (PR #65).

* `uce`: index the chromosome of each gene by position before handing it to UCE, which looks it up as `chroms[choice_idx]`. pandas 3 no longer falls back to positions for integer keys on an index of gene symbols, so `uce` failed on every dataset with a `KeyError` (PR #64).

* `uce`: set the gene symbols as `var_names` without an index name. The common datasets in LaminDB store `feature_name` as categorical, and anndata refuses to write an index whose name is also a column with other values (PR #54).

* `geneformer`: carry the position of each test cell through tokenization, as in openproblems-bio/task_batch_integration#130, and stop before fine-tuning if the tokenizer left out a test cell because none of its genes are in Geneformer's vocabulary. Before, such a cell made the tokenizer fail with `'NoneType' object has no attribute 'items'`, as it only handles left-out cells when a cell attribute is passed.

* `scgpt_zeroshot`: drop the `anndata<0.12` and `zarr<3` pins, which cannot read zarr v3, and build the embedding AnnData itself instead of with `embed_data(return_new_adata=True)` (PR #54).

# task_label_projection 2.1.0

## NEW FUNCTIONALITY

* Add new method: `joint_scanvi_pro` (`JointScANVI-Pro`), a dual-dispersion (`gene` + `gene-batch`) joint transductive `SCVI -> SCANVI` label projection method with rare-class specificity marker rescue, matched probability-space latent kNN/LogReg calibration, and per-query-batch cosine manifold smoothing.

* Add new method: CellMapper, which is a k-NN based approach to map cells across representations and can be used for label projection. Two versions are included here, one based on PCA or CCA embeddings (`linear`) and one based on an scvi embedding (`scvi`) (PR #22)

* `run_benchmark`: run parameterised methods once per named paramset from `info.variants` or the new `--paramsets` file, tag scores with `paramset_name`/`paramset`, and allow `--methods_include`/`--methods_exclude` to target `<method_id>.<paramset_name>`, using the paramset helpers in `common/nextflow_helpers/helper.nf` (PR #38).

* Clean up the method `info.variants` so they work as paramsets: drop the legacy `*_scran` and empty variants (`knn`, `logistic_regression`, `mlp`, `naive_bayes`, `xgboost`, `scanvi_scarches`, `scgpt_finetuned`, `scgpt_zeroshot`, `seurat_transferdata`, `singler`), rename the remaining variants of `cellmapper_linear`, `cellmapper_scvi`, `scanvi` and `scprint` to short names, and make `--use_rep` of `cellmapper_linear` optional so its `cca` variant can fall back to CCA (PR #38).

## MAJOR CHANGES

* Update the image version from :1.0.0 to :1 for `openproblems/base_*` images (PR #21)

## MINOR CHANGES

* Update scPRINT to better handle large datasets, including a new default model (PR #20)

* Update Geneformer for new model versions (PR #24)

* Update scPRINT to use latest stable version (2.3.5) with compatible dependencies and fixed installation method (PR #25)

* Update Viash version to v0.9.4 (PR #23)

* Fix `scprint`, `scgpt_zeroshot`, `scgpt_finetuned` and `geneformer` failing on the larger datasets: embed in chunks, point triton at its bundled ptxas, add `scgpt_finetuned` defaults and bump resources (PR #37).

* Run `geneformer`, `uce`, `scgpt_finetuned` and `scprint` with the new `hugegpu` label, bump `uce` to `veryhightime`, and move `scanvi_scarches` to `biggpu` for more host memory (PR #47).

* Bump `geneformer` to `veryhightime`, as it hit the 8 h walltime on `dkd` (PR #50).

## BUG FIXES

* `singler`, `seurat_transferdata`: migrate from the CRAN `anndata` package to `anndataR`. `openproblems/base_r:1` no longer ships `anndata`, so both methods failed on every dataset (PR #50).

* `process_dataset`: `--seed 0` was ignored when selecting the held-out test batches (PR #49, based on #41).

* `uce`: embed the test cells instead of the first training cells. The test pass read the training counts, so UCE scored at chance level in every previous release (PR #47).

* `geneformer`: pin `pandas<3`. The `openproblems/base_pytorch_nvidia:1` image now ships pandas 3, which breaks Geneformer's tokenizer (PR #47).

* `accuracy`: compare labels as arrays. Predictions written with a newer anndata store their obs index as a string array, which made the pandas Series comparison fail (PR #48).

* `scgpt_zeroshot`: pin `anndata<0.12`, `pandas<3` and `zarr<3`. scGPT still passes the removed `dtype` argument to `AnnData()` (PR #48).

# task_label_projection 2.0.0

A major update to the OpenProblems framework, switching from a Python-based framework to a Viash + Nextflow-based framework. This update features the same concepts as the previous version, but with a new implementation that is more flexible, scalable, and maintainable.

## Migration

* Added expected input/output interfaces in `src/api` and document them in `README.md`.

* Store common resources used across tasks in a git submodule `common`.

* Methods, metrics, workflows and other components are implemented as Viash components with a per-component Docker image.

## New functionality

* Switched to larger datasets derived from CELLxGENE.

* Added scGPT zero shot (PR #2).

* Added scGPT fine-tuned (PR #3).

* Added SCimilarity (PR #4).

* Added UCE method (PR #6).

* Added geneformer (PR #7, #16).

* Added scPRINT (PR #8).

## Major changes

* Updated the task API (PR #9).

## Bug fixes

* Convert to dgCMatrix in SingleR (PR #5).

* Multiple fixes prior to release (PR #11, #13, #14, #15, #17).

## Documentation

* Update README (PR #10).


# task_label_projection 1.0.0

This version can be found [here](https://github.com/openproblems-bio/openproblems/tree/v1.0.0/openproblems/tasks/label_projection).
