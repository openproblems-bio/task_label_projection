include { checkItemAllowed; paramsetsFromVariants; expandParamsets; methodMatchesParamset; checkMethodAllowed; readTaskResources; readTaskAttempts; laminUri } from "${meta.resources_dir}/helper.nf"

workflow auto {
  findStates(params, meta.config)
    | meta.workflow.run(
      auto: [publish: "state"]
    )
}

// construct list of methods and control methods
methods = [
  majority_vote,
  random_labels,
  true_labels,

  // the models of the foundation model methods, stored in LaminDB by
  // scripts/create_resources/upload_models.py. A string, not file(): only nf-lamin knows lamin://,
  // and it is only loaded in runs that publish to LaminDB
  geneformer.run(
    args: [model_dir: "lamin://openproblems-bio/openproblems/artifact/rOJvSaP5AIVLrz2a0000"]
  ),
  knn,
  logistic_regression,
  mlp,
  naive_bayes,
  scanvi,
  scanvi_scarches,
  cellmapper_linear,
  cellmapper_scvi,

  scgpt_finetuned.run(
    args: [model: "lamin://openproblems-bio/openproblems-staging/artifact/zYktdIsn9p4zJ1La0000"]
  ),
  scgpt_zeroshot.run(
    args: [model: "lamin://openproblems-bio/openproblems-staging/artifact/zYktdIsn9p4zJ1La0000"]
  ),
  scimilarity.run(
    args: [model: "lamin://openproblems-bio/openproblems-staging/artifact/e2SDvBc8KAdv8jAR0000"]
  ),
  scimilarity_knn.run(
    args: [model: "lamin://openproblems-bio/openproblems-staging/artifact/e2SDvBc8KAdv8jAR0000"]
  ),
  scprint.run(
    args: [model_dir: "lamin://openproblems-bio/openproblems/artifact/58ds16qVaqKOMH8l0000"]
  ),
  seurat_transferdata,
  singler,
  uce.run(
    args: [model: "lamin://openproblems-bio/openproblems-staging/artifact/S35YpvRLJKj84JWk0000"]
  ),
  xgboost
]

// construct list of metrics
metrics = [
  accuracy,
  f1
]

// the file names of the outputs that can be stored with --store_steps
store_filenames = [
  method: "prediction.anndata.zarr",
  metric: "score.json"
]

// which methods are run on a dataset: only on the normalisation the component
// is asking for, only for its own paramsets, and only if allowed by
// --methods_include/--methods_exclude
method_filter = { id, state, comp ->
  def norm = state.dataset_uns.normalization_id
  def pref = comp.config.info.preferred_normalization
  // if the preferred normalisation is none at all,
  // we can pass whichever dataset we want
  def norm_check = (norm == "log_cp10k" && pref == "counts") || norm == pref
  def paramset_check = methodMatchesParamset(state, comp.config.name)
  def method_check = checkMethodAllowed(
    comp.config.name,
    state.paramset_name,
    state.methods_include,
    state.methods_exclude
  )

  norm_check && paramset_check && method_check
}

// which metrics are run on a prediction: the ones the user asked for
metric_filter = { id, state, comp ->
  checkItemAllowed(
    comp.config.name,
    state.metrics_include,
    state.metrics_exclude,
    "metrics_include",
    "metrics_exclude"
  )
}

// the id of a run is the chain of steps that led to it:
// <dataset_id>/<method_id>/<paramset_name>/<metric_id>
method_run_id = { id, state, comp ->
  id + "/" + comp.config.name + "/" + (state.paramset_name ?: "default")
}
metric_run_id = { id, state, comp ->
  id + "/" + comp.config.name
}

// the runs of a step that will be attempted: one per component that passes the
// filter. what a run is, is recorded here rather than derived from its id. the
// uids tell which version of the dataset and of the component a run used, so a
// later benchmark can tell whether it would be any different.
def attemptedRuns(ch, String step, List components, Closure filter, Closure run_id) {
  ch.flatMap{ id, state ->
    def component_uids = (state.component_uids ?: []).collectEntries{ it.tokenize(":") }
    components
      .findAll{ comp -> filter(id, state, comp) }
      .collect{ comp ->
        def new_id = run_id(id, state, comp)
        def run = [
          run_id: new_id,
          // the run of which this run used the output
          parent_run_id: step == "method" ? null : id,
          step: step,
          dataset_id: state.dataset_uns.dataset_id,
          normalization_id: state.dataset_uns.normalization_id,
          method_id: step == "method" ? comp.config.name : state.method_id,
          paramset_name: state.paramset_name,
          paramset: state.paramset,
          metric_component: step == "metric" ? comp.config.name : null,
          component_uid: component_uids[comp.config.namespace + "/" + comp.config.name],
          dataset_artifacts: [
            train: laminUri(state.input_train),
            test: laminUri(state.input_test),
            solution: laminUri(state.input_solution)
          ]
        ]
        [new_id, [run: run]]
      }
  }
}

// the runs of a step that finished, with the resources they used, and for a
// metric, its scores. if the step is listed in --store_steps, the output of a
// run is published at its id, so next to the outputs of the steps it was
// derived from.
def finishedRuns(ch, String step) {
  ch.map{ id, state ->
    def output_file = state[step + "_output"]
    def run = [run_id: id, resources: readTaskResources(output_file)]
    if (state.score_uns) {
      run += state.score_uns.subMap(["metric_ids", "metric_values"])
    }
    if (step in (state.store_steps ?: [])) {
      run.output = id + "/" + store_filenames[step]
    }
    [id, [run: run, output_file: output_file]]
  }
}

workflow run_wf {
  take:
  input_ch

  main:

  /****************************
   * EXTRACT DATASET METADATA *
   ****************************/
  dataset_ch = input_ch
    // store join id
    | map{ id, state -> 
      [id, state + ["_meta": [join_id: id]]]
    }

    // extract the dataset metadata
    | extract_uns_metadata.run(
      fromState: [input: "input_solution"],
      toState: { id, output, state ->
        state + [
          dataset_uns: readYaml(output.output).uns
        ]
      }
    )

  /***************************
   * RUN METHODS AND METRICS *
   ***************************/
  paramset_ch = dataset_ch

    // expand the channel so parameterised methods run once per paramset.
    // the paramsets are read from the --paramsets file if provided, and
    // default to the method components' info.variants.
    | flatMap { id, state ->
      def method_paramsets = state.paramsets
        ? readYaml(state.paramsets)
        : paramsetsFromVariants(methods)
      expandParamsets(id, state, method_paramsets)
    }

  method_ch = paramset_ch

    // run all methods
    | runEach(
      components: methods,
      filter: method_filter,
      id: method_run_id,

      // use 'fromState' to fetch the arguments the component requires from the overall state,
      // along with the paramset arguments (if any)
      fromState: { id, state, comp ->
        def new_args = [
          input_train: state.input_train,
          input_test: state.input_test
        ]
        if (comp.config.info.type == "control_method") {
          new_args.input_solution = state.input_solution
        }
        new_args + (state.paramset ?: [:])
      },

      // use 'toState' to publish that component's outputs to the overall state
      toState: { id, output, state, comp ->
        state + [
          method_id: comp.config.name,
          method_run_id: id,
          method_output: output.output
        ]
      }
    )

  metric_ch = method_ch

    // run all metrics
    | runEach(
      components: metrics,

      filter: metric_filter,
      id: metric_run_id,

      // use 'fromState' to fetch the arguments the component requires from the overall state
      fromState: [
        input_solution: "input_solution", 
        input_prediction: "method_output"
      ],
      // use 'toState' to publish that component's outputs to the overall state
      toState: { id, output, state, comp ->
        state + [
          metric_id: comp.config.name,
          metric_output: output.output
        ]
      }
    )

  // read the scores, tagged with the paramset used for the method (null for
  // control methods and methods without paramsets) and with the ids of the
  // runs that produced them, so their resource usage can be found in the trace
  scored_ch = metric_ch
    | map{ id, state ->
      def score_uns = readJson(state.metric_output) + [
        paramset_name: state.paramset_name,
        paramset: state.paramset,
        metric_component: state.metric_id,
        metric_run_id: id,
        run_ids: [state.method_run_id]
      ]
      [id, state + [score_uns: score_uns]]
    }

  score_ch = scored_ch
    | joinStates { ids, states ->
      ["output", [score_uns: states.collect{it.score_uns}]]
    }

  /*******************
   * RECORD THE RUNS *
   *******************/
  attempted_ch = attemptedRuns(paramset_ch, "method", methods, method_filter, method_run_id)
    | mix(attemptedRuns(method_ch, "metric", metrics, metric_filter, metric_run_id))
    | joinStates { ids, states ->
      ["output", [attempted_runs: states.collect{it.run}]]
    }

  finished_ch = finishedRuns(method_ch, "method")
    | mix(finishedRuns(scored_ch, "metric"))

  // the outputs of the steps listed in --store_steps, published below. the
  // process that does so gets its own tag, so its trace is not mistaken for
  // that of the run
  stored_files_ch = finished_ch
    | filter{ id, state -> state.run.output }
    | map{ id, state -> ["store:" + id, [state.output_file], [state.run.output]] }

  finished_runs_ch = finished_ch
    | joinStates { ids, states ->
      ["output", [finished_runs: states.collect{it.run}]]
    }

  /*******************
   * GATHER METADATA *
   *******************/
  meta_ch = dataset_ch
    // only keep one of the normalization methods
    | filter{ id, state ->
      state.dataset_uns.normalization_id == "log_cp10k"
    }
    | joinStates { ids, states ->
      // gather the dataset metadata, without the normalization id
      def dataset_uns = states.collect{state ->
        def uns = state.dataset_uns.clone()
        uns.remove("normalization_id")
        uns
      }

      // gather the task info and annotate it with the commit and timestamp
      def task_info = readYaml(meta.resources_dir.resolve("_viash.yaml"))
      // commitId is null when nextflow runs from a local checkout instead of a revision
      if (workflow.commitId) {
        task_info.commit = workflow.commitId
      }
      // the launch time -- workflow.complete is only known once the run is over
      task_info.timestamp = workflow.start.toInstant()
        .truncatedTo(java.time.temporal.ChronoUnit.SECONDS).toString()

      def new_state = [
        dataset_uns: dataset_uns,
        task_info: task_info,
        _meta: states[0]._meta
      ]

      ["output", new_state]
    }

  /*********************
   * WRITE THE RESULTS *
   *********************/
  output_ch = score_ch
    | mix(meta_ch, attempted_ch, finished_runs_ch)
    | joinStates{ ids, states ->
      def merged = states.inject([:]) { acc, m -> acc + m }

      // a run that was attempted but did not finish, failed
      def attempted_runs = merged.attempted_runs ?: []
      def finished_runs = (merged.finished_runs ?: []).collectEntries{ [it.run_id, it] }

      // how each attempt at a run ended, as listed in the trace file of nextflow:
      // the exit code, the work directory, and for a failed run, the resources it
      // used and the last lines of its stderr. empty if the trace is not enabled.
      def attempts = readTaskAttempts(attempted_runs.collect{ it.run_id })

      def runs = attempted_runs.collect{ run ->
        def finished = finished_runs[run.run_id]
        def run_attempts = attempts[run.run_id] ?: []
        def last_attempt = run_attempts ? run_attempts.last() : [:]
        def record = run + [status: finished ? "succeeded" : "failed"]
        if (last_attempt.exit_code != null) {
          // 0: succeeded, 99: not applicable to this dataset,
          // 130-145: killed, usually for using too much memory or time
          record.exit_code = last_attempt.exit_code
        }
        record += finished ?: last_attempt.subMap(["resources", "error"])
        if (run_attempts.size() > 1) {
          // the attempts before the last one, e.g. when a run was retried with more memory
          record.previous_attempts = run_attempts.init().collect{
            it.subMap(["exit_code", "resources", "error", "work_dir"])
          }
        }
        if (last_attempt.work_dir) {
          record.work_dir = last_attempt.work_dir
        }
        record
      }

      // store the scores, runs, dataset metadata, component configs and task info in one directory
      def results = [
        "score_uns.yaml": merged.score_uns,
        "runs.yaml": runs,
        "dataset_uns.yaml": merged.dataset_uns,
        "method_configs.yaml": methods.collect{it.config},
        "metric_configs.yaml": metrics.collect{it.config},
        "task_info.yaml": merged.task_info
      ]
      def results_dir = tempDir("results")
      results.each{ filename, data ->
        results_dir.resolve(filename).write(toYamlBlob(data))
      }

      [ids[0], [output_results: results_dir, _meta: merged._meta]]
    }

  /*****************
   * REPORT ON RUN *
   *****************/
  // process the results as for the website, to review the quality control of
  // this run. a failure in these steps is ignored (see the labels configs in
  // common/nextflow_helpers), and the report is published on its own, so it
  // never holds up the results. like the results, it is published as one
  // directory, which nf-lamin registers as one artifact instead of one per file.
  report_files_ch = output_ch
    | process_task_results.run(
      fromState: { id, state ->
        def results_dir = state.output_results
        [
          input_task_info: results_dir.resolve("task_info.yaml"),
          input_dataset_info: results_dir.resolve("dataset_uns.yaml"),
          input_method_configs: results_dir.resolve("method_configs.yaml"),
          input_metric_configs: results_dir.resolve("metric_configs.yaml"),
          input_scores: results_dir.resolve("score_uns.yaml"),
          input_runs: results_dir.resolve("runs.yaml")
        ]
      },
      toState: { id, output, state -> output }
    )
    | map { id, state ->
      def files = [
        output_combined: "task_results.json",
        output_report: "report.html",
        output_quality_control: "quality_control.json",
        output_results: "results.json",
        output_task_info: "task_info.json",
        output_dataset_info: "dataset_info.json",
        output_method_info: "method_info.json",
        output_metric_info: "metric_info.json"
      ].findAll { key, name -> state[key] }
      def report_dir = tempDir("report")
      files.each{ key, name ->
        state[key].copyTo(report_dir.resolve(name))
      }
      ["report", [report_dir], ["report"]]
    }

  /***********************
   * PUBLISH OTHER FILES *
   ***********************/
  stored_files_ch
    | mix(report_files_ch)
    | publishFilesProc

  emit:
  output_ch
}
