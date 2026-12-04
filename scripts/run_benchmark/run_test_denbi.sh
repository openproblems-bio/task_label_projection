#!/bin/bash

# Small test run of task_label_projection on the de.NBI BiBiGrid cluster (via Seqera).
# Uses the tiny resources_test datasets, so it finishes in well under an hour, but it still touches
# every node type: CPU methods/metrics on the `cpu` partition, `gpu` methods (scanvi, scgpt_zeroshot, ...)
# on the T4s, `biggpu` methods (scanvi_scarches) on the A40 and `hugegpu` methods (geneformer, uce,
# scgpt_finetuned, scprint) on the H200s.

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

set -e

# generate a unique id
RUN_ID="testrun_$(date +%Y-%m-%d_%H-%M-%S)"
publish_dir="/vol/scratch/results/task_label_projection/${RUN_ID}"

# write the parameters to file
cat > /tmp/params.yaml << HERE
input_states: s3://openproblems-data/resources_test/task_label_projection/**/state.yaml
rename_keys: 'input_train:output_train;input_test:output_test;input_solution:output_solution'
output_state: "state.yaml"
publish_dir: "$publish_dir"
HERE

tw launch https://github.com/openproblems-bio/task_label_projection.git \
  --revision build/main \
  --pull-latest \
  --main-script target/nextflow/workflows/run_benchmark/main.nf \
  --workspace 53907369739130 \
  --compute-env denbi_bibigrid_cpu \
  --params-file /tmp/params.yaml \
  --entry-name auto \
  --config common/nextflow_helpers/labels_denbi.config \
  --labels task_label_projection,test,denbi
