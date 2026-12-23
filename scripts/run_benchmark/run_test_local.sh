#!/bin/bash

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

set -e

# TODO: remove once viash generates configs the strict parser accepts, see viash-io/viash#806
export NXF_SYNTAX_PARSER="${NXF_SYNTAX_PARSER:-v1}"
# the configs viash 0.9.7 generates do not parse on Nextflow 26
export NXF_VER="${NXF_VER:-25.04.6}"

echo "Running benchmark on test data"
echo "  Make sure to run 'scripts/project/build_all_docker_containers.sh'!"

# generate a unique id
RUN_ID="testrun_$(date +%Y-%m-%d_%H-%M-%S)"
publish_dir="temp/results/${RUN_ID}"

# only the control methods and a few methods that run on a CPU: the foundation
# models need a GPU and download their models from S3
nextflow run . \
  -main-script target/nextflow/workflows/run_benchmark/main.nf \
  -profile docker \
  -resume \
  -with-trace "$publish_dir/trace.txt" \
  -c common/nextflow_helpers/labels_ci.config \
  --id cxg_immune_cell_atlas \
  --input_train resources_test/task_label_projection/cxg_immune_cell_atlas/train.anndata.zarr \
  --input_test resources_test/task_label_projection/cxg_immune_cell_atlas/test.anndata.zarr \
  --input_solution resources_test/task_label_projection/cxg_immune_cell_atlas/solution.anndata.zarr \
  --methods_include "majority_vote;random_labels;true_labels;knn;logistic_regression" \
  --output_state state.yaml \
  --publish_dir "$publish_dir"
