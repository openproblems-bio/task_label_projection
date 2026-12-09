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
