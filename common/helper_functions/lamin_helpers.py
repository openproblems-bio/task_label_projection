"""Shared steps of the scripts that store the data of a task in LaminDB.

Meant for the uv scripts in `scripts/` of a task repository, which get this module and its
dependencies by depending on the `common` submodule:

    # /// script
    # requires-python = ">=3.12,<3.15"
    # dependencies = ["openproblems-common"]
    #
    # [tool.uv.sources]
    # openproblems-common = { path = "../../common", editable = true }
    # ///
    import lamin_helpers as helpers

The task is read from `_viash.yaml`, the instance from the `.lamin` directory in the root
of the repository, unless another one is chosen with `connect()` or `--instance`. That default
is the staging instance, to prototype on; the production instance only takes releases. A task
that has a space in LaminDB names it in `info.lamin_space` of `_viash.yaml`: everything that is
made here then goes to that space, instead of to the space `all`.

The scripts of a task declare what is specific to it and call `process_datasets()`,
`collect_datasets()`, `run_benchmark()` or the test resource helpers at the end of this module.
"""

import argparse
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import lamindb as ln
import yaml


def git(*args):
  return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


REPO_ROOT = Path(git("rev-parse", "--show-toplevel"))
PROJECT_CONFIG = yaml.safe_load((REPO_ROOT / "_viash.yaml").read_text())
TASK = PROJECT_CONFIG["name"]
PROJECT = f"{PROJECT_CONFIG['organization']}/{TASK}"
REPO_URL = PROJECT_CONFIG["links"]["repository"]
# the name of the space of the task in LaminDB, if it has one
SPACE = (PROJECT_CONFIG.get("info") or {}).get("lamin_space")
DEFAULT_INSTANCE = (REPO_ROOT / ".lamin" / "current_instance").read_text().strip()
INSTANCE = DEFAULT_INSTANCE
# the public OpenProblems instance other repositories pin artifacts from; launching on it
# always needs a release, even when it is the default instance of the repository
PRODUCTION = "openproblems-bio/openproblems"

# the de.NBI cluster, through Seqera
SEQERA_WORKSPACE = "53907369739130"
SEQERA_COMPUTE_ENV = "denbi_bibigrid_cpu"
SCRATCH_DIR = "/vol/scratch/results"

# LaminDB and S3 both allow keys of up to 1024 characters; a zarr store adds the paths
# inside it to the key of each of its files
MAX_KEY_LENGTH = 1024
# the version of a transform is stored in a column this wide
MAX_VERSION_LENGTH = 30
ZARR_PATH_LENGTH = 200


def connect(instance=None):
  """Connect to `instance`, by default the one in the .lamin directory.

  Any other instance needs ALLOW_INSTANCE=1, so that nothing ends up there by accident.
  """
  global INSTANCE
  instance = instance or DEFAULT_INSTANCE
  if instance != DEFAULT_INSTANCE and os.environ.get("ALLOW_INSTANCE") != "1":
    raise ValueError(f"Refusing to use '{instance}', set ALLOW_INSTANCE=1 if you mean it")
  if ln.setup.settings.instance.slug != instance:
    # only for this process, the default instance stays as it is
    ln.connect(instance)
  INSTANCE = instance


def check_instance():
  """Make sure lamindb is connected to the chosen instance, e.g. not to one set in the environment."""
  instance = ln.setup.settings.instance.slug
  if instance != INSTANCE:
    raise RuntimeError(f"Connected to '{instance}' instead of '{INSTANCE}'")


def get_space():
  """The space of the task in the instance, or None if the task has none.

  Looked up by name in the instance connected to. A space the instance does not have is an
  error, so that nothing ends up in the space `all` instead.
  """
  if SPACE is None:
    return None
  check_instance()
  return ln.Space.get(name=SPACE)


def track(script):
  """Track a run of `script`, given as its path from the root of the repository.

  The run is labelled with the project of the task, which is created if needed. The run and
  what it makes go to the space of the task.
  """
  check_instance()
  project = get_project()
  # every task has its scripts at the same paths, so the task is part of the key
  # called from here, ln.track() would take this module as the source code of the script
  ln.track(key=f"{TASK}/{script}", project=project, space=get_space(), path=REPO_ROOT / script)
  link_to_github(script)


def link_to_github(script):
  """Point the transform of the current run to the script on GitHub.

  Only done when the script is committed and pushed, so the link shows the code that ran.
  """
  commit = git("rev-parse", "HEAD")
  if git("status", "--porcelain", "--", str(REPO_ROOT / script)) or not git("branch", "-r", "--contains", commit):
    print(f"Not linking to GitHub: {script} has uncommitted or unpushed changes")
    return
  transform = ln.context.transform
  transform.reference = f"{REPO_URL}/blob/{commit}/{script}"
  transform.reference_type = "url"
  transform.save()


def get_project():
  """Get the project of the task, create it if needed."""
  project = ln.Project.filter(name=PROJECT).one_or_none()
  if project is None:
    project = ln.Project(name=PROJECT, url=REPO_URL, space=get_space()).save()
  return project


def component_source(target_dir, root=REPO_ROOT):
  """Describe what a built component runs: its arguments, engines and resource files.

  This text is the source code of the transform of a component, so the component gets a new
  version in LaminDB exactly when the text changes. Labels, descriptions and the commit the
  component was built from are left out, so that they do not make it look changed. `root` is
  the repository the component was built in, which has the script of the component.
  """
  target_dir = Path(target_dir)
  config = yaml.safe_load((target_dir / ".config.vsh.yaml").read_text())
  source_dir = Path(root) / Path(config["build_info"]["config"]).parent
  arguments = [
    {key: arg[key] for key in ["name", "type", "direction", "required", "multiple", "default"] if key in arg}
    for group in config.get("argument_groups", [])
    for arg in group["arguments"]
  ]
  spec = {
    "task": TASK,
    "namespace": config["namespace"],
    "name": config["name"],
    "arguments": arguments,
    "engines": config.get("engines", []),
  }
  parts = [yaml.safe_dump(spec, sort_keys=False)]
  for resource in config.get("resources", []):
    # resources are copied next to the built component, except for its script
    file = target_dir / resource["path"]
    if not file.exists():
      file = source_dir / resource["path"]
    parts.append(f"# --- {resource['path']}\n{file.read_text()}")
  return "\n".join(parts)


def register_components(target_dirs, root=REPO_ROOT, create=True):
  """Get or create the transform of each built component.

  Returns the uid of each transform by `<namespace>/<name>`. A component that was registered
  before gets the uid it had then, so a uid that differs from an earlier run means the
  component changed. With `create=False`, a component that is not registered yet gets None.
  """
  from lamindb_setup.core.hashing import hash_string

  check_instance()
  project = get_project() if create else None
  space = get_space() if create else None
  uids = {}
  for target_dir in target_dirs:
    config = yaml.safe_load((Path(target_dir) / ".config.vsh.yaml").read_text())
    name = f"{config['namespace']}/{config['name']}"
    key = f"{TASK}/{name}"
    source = component_source(target_dir, root)
    transform = ln.Transform.filter(key=key, hash=hash_string(source)).first()
    if transform is None and create:
      transform = ln.Transform(
        key=key, source_code=source, kind="script", description=config.get("label"), space=space
      ).save()
      transform.projects.add(project)
    uids[name] = transform.uid if transform else None
  return uids


def save_artifact(path, key, description):
  """Store `path` as an artifact under `key`, or get the one with the same key and content.

  lamindb returns an artifact with the same content even if it has another key or is in
  another space than that of the task, which would put a file under the wrong key or from the
  wrong space in a collection. In that case a new artifact is made.
  """
  space = get_space()
  fields = {"key": key, "description": description, "overwrite_versions": False, "space": space}
  artifact = ln.Artifact(path, **fields)
  if artifact.key != key or (space and artifact.space != space):
    same = {"key": key, "hash": artifact.hash, **({"space": space} if space else {})}
    artifact = ln.Artifact.filter(**same).first() or ln.Artifact(path, **fields, skip_hash_lookup=True)
  return artifact.save()


def save_collection(output_dir, files, key, description):
  """Store each file as an artifact under `key` and group them in a collection with that key.

  Earlier versions keep their files, so a pinned version of the collection stays downloadable.
  """
  artifacts = [
    save_artifact(Path(output_dir) / file, key=f"{key}/{file}", description=f"{description}: {file}")
    for file in files
  ]
  return collect(artifacts, key, description)


def collect(artifacts, key, description):
  """Group `artifacts` in a collection with this key, or get the one that already does."""
  # lamindb would return a collection with the same content under another key, and give it
  # this key, so look for one with this key and these artifacts instead
  ids = {artifact.id for artifact in artifacts}
  collection = next(
    (c for c in ln.Collection.filter(key=key) if set(c.artifacts.values_list("id", flat=True)) == ids),
    None,
  )
  if collection is None:
    collection = ln.Collection(artifacts, key=key, description=description, skip_hash_lookup=True, space=get_space())
    # a key has a collection of the same content only once: on saving a second one, lamindb
    # adds these artifacts to the first one and returns that
    same = ln.Collection.filter(key=key, hash=collection.hash).first()
    if same is not None:
      raise RuntimeError(
        f"The collection {same.uid} has the key '{key}' and the same content, in other artifacts, "
        "e.g. those of another space. LaminDB keeps one such collection: delete that one to make this one"
      )
    collection.save()
  print(f"lamin://{INSTANCE}/collection/{collection.uid}")
  return collection


def artifact_uri(artifact):
  """The uri to pass an artifact to a workflow with, so that nf-lamin links the run to it."""
  return f"lamin://{INSTANCE}/artifact/{artifact.uid}"


@dataclass
class Revision:
  """A built revision of the repository, e.g. the branch `build/main` or the release tag `v1.0.0`."""

  name: str
  commit: str
  version: str

  @property
  def release(self):
    """`vMAJOR.MINOR` if this is a release or release candidate, else None."""
    match = re.fullmatch(r"(\d+)\.(\d+)\.\d+(-rc\d+)?", self.version)
    return f"v{match[1]}.{match[2]}" if match else None

  @property
  def dataset_version(self):
    """The folder of the task datasets this revision makes and uses.

    Release candidates and patch releases of a minor version share it, so they overwrite
    each other's datasets; any other revision uses `dev`.
    """
    return self.release or "dev"

  def extract(self):
    """Write the built repository at this revision to a temporary directory, and return it."""
    root = Path(tempfile.mkdtemp())
    archive = subprocess.run(
      ["git", "archive", self.commit, "_viash.yaml", "src", "target"], capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
      tar.extractall(root, filter="data")
    return root


def checkout(revision):
  """Look up `revision`, a branch or tag of the repository on GitHub.

  Call `connect()` first: only a release can run on the production instance, or on an instance
  other than the default one, since the Docker images of a moving branch cannot be rebuilt.
  """
  git("fetch", "--quiet", "origin", revision)
  # an annotated tag is an object of its own: take the commit it points to
  commit = git("rev-parse", "FETCH_HEAD^{commit}")
  version = str(yaml.safe_load(git("show", f"{commit}:_viash.yaml"))["version"])
  revision = Revision(name=revision, commit=commit, version=version)
  if (INSTANCE == PRODUCTION or INSTANCE != DEFAULT_INSTANCE) and revision.release is None:
    raise ValueError(f"Only a release can run on '{INSTANCE}', not '{revision.name}' ({revision.version})")
  return revision


def make_parser(description):
  """The arguments every launch script takes: --revision, --instance and --dry-run."""
  parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
    "--revision",
    default="build/main",
    help="the built branch or release tag to run, e.g. v1.0.0 (default: build/main)",
  )
  parser.add_argument(
    "--instance",
    help=(
      f"the LaminDB instance to use (default: {DEFAULT_INSTANCE}); any other needs ALLOW_INSTANCE=1, "
      f"and running on '{PRODUCTION}' needs a release"
    ),
  )
  parser.add_argument(
    "--test",
    action="store_true",
    help=f"run on the test resources instead of the full datasets, as a rehearsal; not on '{PRODUCTION}'",
  )
  parser.add_argument("--dry-run", action="store_true", help="show what would be launched or stored, without doing it")
  return parser


def setup(args):
  """Connect to the instance and look up the revision the arguments of `make_parser()` ask for."""
  connect(args.instance)
  if args.test and INSTANCE == PRODUCTION:
    raise ValueError(f"Test runs are for trying things out, which '{PRODUCTION}' is not for")
  return checkout(args.revision)


def dataset_version(revision, test=False):
  """The folder of the task datasets: that of the revision, or `test` for those made from the test resources."""
  return "test" if test else revision.dataset_version


def check_key_length(key):
  """Fail if a key under which a zarr store is published could get too long for LaminDB or S3."""
  if len(key) + ZARR_PATH_LENGTH > MAX_KEY_LENGTH:
    raise ValueError(
      f"The key '{key}' is {len(key)} characters long, which leaves less than {ZARR_PATH_LENGTH} "
      f"characters for the paths inside a zarr store (the limit is {MAX_KEY_LENGTH})"
    )


def main_script(workflow):
  """The main script of a workflow, e.g. `run_benchmark`, or of a component, e.g. `dataset_simulators/dyngen`.

  Viash exports every component as a Nextflow workflow as well, so a component can be launched
  on its own: by `<namespace>/<name>`.
  """
  path = workflow if "/" in workflow else f"workflows/{workflow}"
  return f"target/nextflow/{path}/main.nf"


def pipeline_transform(workflow, revision, create=True):
  """Get or create the transform of a workflow at a revision, for nf-lamin to track its run with.

  Left to itself, nf-lamin makes the transform, with the name of the revision as its version.
  A run that is launched by commit has no such name, so nf-lamin takes the commit, which is
  too long for LaminDB: the run is not tracked, and its outputs end up in the storage of the
  instance without being registered. Launching by name tracks the run, but not what it ran: a
  branch can move between looking it up and the start of the run. So the transform is made
  here and passed to nf-lamin (`lamin.transform_uid`), and the run is launched by commit.

  A release has its tag as version, like the transform nf-lamin would make for it; any other
  revision has its name and commit. With `create=False`, a transform that does not exist yet
  gives None.
  """
  check_instance()
  key = f"{REPO_URL}:{main_script(workflow)}"
  version = revision.name if revision.release else f"{revision.name}@{revision.commit[:7]}"
  if len(version) > MAX_VERSION_LENGTH:
    version = revision.commit[:12]
  transform = ln.Transform.filter(key=key, version_tag=version).first()
  if transform is None and create:
    # without `revises`, LaminDB hands back the latest transform of the key instead of making
    # a new version, as these have no source code: the run would be tracked as an older commit
    latest = ln.Transform.filter(key=key, is_latest=True).first()
    transform = ln.Transform(
      key=key,
      version_tag=version,
      revises=latest,
      kind="pipeline",
      reference=f"{REPO_URL}/tree/{revision.commit}",
      reference_type="url",
      description=f"{workflow} of {TASK} ({revision.name})",
      space=get_space(),
    ).save()
    transform.projects.add(get_project())
  return transform


def workspace_secrets(dry_run=False):
  """The names of the secrets of the Seqera workspace. A dry run goes on without them if tw can't list them."""
  try:
    out = subprocess.run(
      ["tw", "-o", "json", "secrets", "list", "--workspace", SEQERA_WORKSPACE],
      check=True, capture_output=True, text=True,
    ).stdout
  except (OSError, subprocess.CalledProcessError):
    if dry_run:
      return []
    raise
  return [secret["name"] for secret in yaml.safe_load(out)["secrets"]]


def launch(workflow, params, prefix, revision, *, labels, dry_run=False):
  """Launch a workflow or component of `revision` on de.NBI through Seqera, see `main_script()`.

  The outputs are published by nf-lamin to the instance connected to, under `prefix`. The run
  and its outputs go to the space of the task. With `dry_run`, the config and params are written
  and printed, but nothing is launched.
  """
  work_dir = Path(tempfile.mkdtemp())
  timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
  helpers_dir = REPO_ROOT / "common" / "nextflow_helpers"

  # in a dry run, a transform that does not exist yet has no uid
  transform = pipeline_transform(workflow, revision, create=not dry_run)
  transform_uid = transform.uid if transform else "<not made yet>"

  # nf-lamin takes the space of the run from its settings, and that of the outputs from the
  # storage location they are published to: the one of the space
  space = get_space()
  settings = {"instance": INSTANCE, "transform_uid": transform_uid, **({"space_uid": space.uid} if space else {})}
  publish_dir = f"lamin://{INSTANCE}?{f'space={space.uid}&' if space else ''}prefix={prefix}"

  config = work_dir / "nextflow.config"
  config.write_text(
    "\n".join([
      (helpers_dir / "labels_denbi.config").read_text(),
      (helpers_dir / "lamin_denbi.config").read_text(),
      "lamin { " + "; ".join(f"{name} = '{value}'" for name, value in settings.items()) + " }",
      f"trace {{ file = '{SCRATCH_DIR}/{prefix}/trace_{timestamp}.txt' }}",
      # The images of a branch build (`build_main`) are pushed again under the same tag, and Docker
      # on the workers keeps running the copy it has. Check the registry for a newer image (one
      # request per task); a release has images tagged with its version, which stay put.
      *([] if revision.release else ["docker { runOptions = '--pull=always' }"]),
    ])
  )
  # HF_TOKEN is optional: only ask for it when the workspace has it
  secrets = ["LAMIN_BOT_API_KEY", *(["HF_TOKEN"] if "HF_TOKEN" in workspace_secrets(dry_run) else [])]
  params_file = work_dir / "params.yaml"
  params_file.write_text(yaml.safe_dump({**params, "publish_dir": publish_dir}, sort_keys=False))

  command = [
    "tw", "launch", REPO_URL,
    # the commit, so a branch that moves on can't run other code than what was looked at
    "--revision", revision.commit,
    "--pull-latest",
    "--main-script", main_script(workflow),
    "--workspace", SEQERA_WORKSPACE,
    "--compute-env", SEQERA_COMPUTE_ENV,
    "--params-file", str(params_file),
    "--config", str(config),
    "--labels", labels,
    "--workspace-secrets", ",".join(secrets),
  ]

  ids = ", ".join(entry["id"] for entry in params.get("param_list", []))
  print(f"{workflow} of {revision.name} ({revision.version}) -> {publish_dir}: {ids}")
  print(f"  config: {config}\n  params: {params_file}")
  if dry_run:
    print("  " + " ".join(command))
  else:
    subprocess.run(command, check=True)


# --- the launch scripts of a task: scripts/create_resources and scripts/run_benchmark ---


def find_datasets(pattern):
  """The uri of the latest version of every artifact whose key matches `pattern`, by the `id` in its key.

  `pattern` is a regular expression with a group `id`, e.g.
  `datasets/scrnaseq/(?P<id>.+)/dataset\\.anndata\\.zarr`.
  """
  check_instance()
  # the part of the pattern before its first group is a plain prefix, which the database can filter on
  prefix = pattern.split("(", 1)[0].replace("\\", "")
  datasets = {}
  for artifact in ln.Artifact.filter(key__startswith=prefix, is_latest=True):
    match = re.fullmatch(pattern, artifact.key)
    if match:
      datasets[match["id"]] = artifact_uri(artifact)
  return datasets


def process_datasets(description, *, common_datasets, test_datasets, outputs, params=None, workflow="process_datasets"):
  """Make the datasets of the task from the common datasets, on de.NBI.

  Launches `workflow` on the latest version of every artifact that matches `common_datasets`
  (with `--test`: `test_datasets`), see `find_datasets()`, as a run of its own so LaminDB links
  each task dataset to the one common dataset it came from. `outputs` gives the file each output
  argument of the workflow writes, and `params` any other arguments. The task datasets are
  published to `<task>/datasets/<version>/<id>/`, see `dataset_version()`.
  """
  parser = make_parser(description)
  parser.add_argument("--ids", type=lambda value: value.split(","), help="comma-separated dataset ids (default: all)")
  args = parser.parse_args()
  revision = setup(args)

  datasets = find_datasets(test_datasets if args.test else common_datasets)
  if args.ids:
    unknown = set(args.ids) - set(datasets)
    if unknown:
      raise SystemExit(f"Unknown dataset ids: {', '.join(sorted(unknown))}")
    datasets = {id: datasets[id] for id in args.ids}
  if not datasets:
    raise SystemExit(f"No {'test' if args.test else 'common'} datasets in {INSTANCE}")

  prefix = f"{TASK}/datasets/{dataset_version(revision, args.test)}"
  for id, uri in sorted(datasets.items()):
    entry = {"id": id, "input": uri, **{arg: f"$id/{file}" for arg, file in outputs.items()}, **(params or {})}
    launch(
      workflow,
      {"param_list": [entry]},
      prefix,
      revision,
      labels=",".join([TASK, "process_datasets", *(["test"] if args.test else [])]),
      dry_run=args.dry_run,
    )


def collect_datasets(description, *, files):
  """Group the task datasets made by `process_datasets()` in the collection `<task>/datasets/<version>`.

  Takes the latest version of each of the `files` of every task dataset. A dataset that misses
  one of them, e.g. because its run failed, is left out.
  """
  args = make_parser(description).parse_args()
  revision = setup(args)
  version = dataset_version(revision, args.test)
  key = f"{TASK}/datasets/{version}"

  datasets = {}
  for artifact in ln.Artifact.filter(key__startswith=f"{key}/", is_latest=True):
    id, file = artifact.key.removeprefix(f"{key}/").rsplit("/", 1)
    if file in files:
      datasets.setdefault(id, {})[file] = artifact

  complete = {id: found for id, found in sorted(datasets.items()) if set(found) == set(files)}
  for id in sorted(set(datasets) - set(complete)):
    print(f"Leaving out {id}: it misses {', '.join(sorted(set(files) - set(datasets[id])))}")
  if not complete:
    raise SystemExit(f"No complete datasets under {key}/ in {INSTANCE}")
  print(f"{len(complete)} datasets: {', '.join(complete)}")

  if args.dry_run:
    return
  artifacts = [artifact for found in complete.values() for artifact in found.values()]
  collect(artifacts, key, f"The datasets of {TASK} {version}")


def datasets_of(collection, inputs):
  """The `inputs` of a workflow for each dataset in a collection, by dataset id.

  `inputs` gives the file of a dataset each input argument gets. A dataset that misses one of
  those files is left out.
  """
  datasets = {}
  for artifact in collection.ordered_artifacts:
    path, file = artifact.key.removeprefix(f"{collection.key}/").rpartition("/")[::2]
    # a collection of a single dataset, such as the test resources, holds its files directly
    id = path or collection.key.rsplit("/", 1)[-1]
    datasets.setdefault(id, {})[file] = artifact_uri(artifact)
  return {
    id: {input: found[file] for input, file in inputs.items()}
    for id, found in datasets.items()
    if all(file in found for file in inputs.values())
  }


def longest_key(prefix, dataset_ids, configs, longest_output):
  """The longest key a stored output can get: <dataset_id>/<method_id>/<paramset_name>/<metric_id>/<file>."""
  methods = [c for c in configs if c["namespace"] != "metrics"]
  paramsets = ["default", *(name for c in methods for name in (c.get("info") or {}).get("variants") or {})]
  segments = [
    prefix,
    max(dataset_ids, key=len),
    max((c["name"] for c in methods), key=len),
    max(paramsets, key=len),
    max((c["name"] for c in configs if c["namespace"] == "metrics"), key=len),
    longest_output,
  ]
  return "/".join(segments)


def run_benchmark(
  description,
  *,
  inputs,
  longest_output,
  component_namespaces=("control_methods", "methods", "metrics"),
  workflow="run_benchmark",
):
  """Run the benchmark on de.NBI, publishing the results to `<task>/runs/run_<timestamp>/`.

  Launches `workflow` on every dataset in a collection, by default the latest version of
  `<task>/datasets/<version>` made by `collect_datasets()`. `inputs` gives the file of a dataset
  each input argument of the workflow gets, `longest_output` the longest file name the workflow
  can publish in a run. Each component in `component_namespaces` is registered as a transform
  first, so that every run in `runs.yaml` records which version of the component it used.
  """
  parser = make_parser(description)
  parser.add_argument("--datasets", help="the uid of the collection of datasets to run on (default: the latest of this version)")
  parser.add_argument(
    "--store-steps",
    type=lambda value: value.split(","),
    default=[],
    help="comma-separated steps of which to also publish the outputs: method, metric (default: none)",
  )
  args = parser.parse_args()
  revision = setup(args)

  if args.datasets:
    collection = ln.Collection.get(args.datasets)
  else:
    key = f"{TASK}/datasets/{dataset_version(revision, args.test)}"
    collection = ln.Collection.filter(key=key).order_by("-created_at").first()
    if collection is None:
      raise SystemExit(f"No collection {key} in {INSTANCE}, see scripts/create_resources/collect_datasets.py")
  uri = f"lamin://{INSTANCE}/collection/{collection.uid}"
  datasets = datasets_of(collection, inputs)
  if not datasets:
    raise SystemExit(f"No complete datasets in {uri}")
  print(f"Datasets from {uri} ({collection.key}): {', '.join(datasets)}")

  root = revision.extract()
  target_dirs = [path.parent for ns in component_namespaces for path in (root / "target/nextflow" / ns).glob("*/.config.vsh.yaml")]
  configs = [yaml.safe_load((dir / ".config.vsh.yaml").read_text()) for dir in target_dirs]

  run_id = datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")
  prefix = f"{TASK}/runs/{run_id}"
  check_key_length(longest_key(prefix, datasets, configs, longest_output))

  # in a dry run, a component that was not registered yet has no uid
  uids = register_components(target_dirs, root, create=not args.dry_run)
  for name, uid in uids.items():
    print(f"  {name}: {uid or 'not registered yet'}")

  params = {
    "param_list": [{"id": id, **dataset} for id, dataset in datasets.items()],
    "component_uids": [f"{name}:{uid}" for name, uid in uids.items() if uid],
  }
  if args.store_steps:
    params["store_steps"] = args.store_steps
  labels = ",".join([TASK, "test" if args.test else "full"])
  launch(workflow, params, prefix, revision, labels=labels, dry_run=args.dry_run)


# --- the test resource scripts of a task: scripts/create_test_resources ---

# whether the test resources are put in `resources_test/` instead of in LaminDB, set by start_test_resources()
LOCAL = False

LAMIN_URI = re.compile(r"lamin://(?P<instance>[^/]+/[^/]+)/(?P<kind>artifact|collection)/(?P<uid>\w+)")
RELEASE_BRANCH = re.compile(r"origin/release/[0-9]+\.[0-9]+\.x")


def start_test_resources(script, description):
  """Parse the arguments of a test resource script and, unless it runs with `--local`, track it in LaminDB.

  `script` is the path of the script (`__file__`). Test resources for the production instance
  are made from a release, see `check_release_checkout()`.
  """
  global LOCAL
  parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument(
    "--instance",
    help=f"the LaminDB instance to store the test resources in (default: {DEFAULT_INSTANCE}); any other needs ALLOW_INSTANCE=1",
  )
  parser.add_argument(
    "--local",
    action="store_true",
    help="put the test resources where scripts/sync_resources.sh would, instead of storing them in LaminDB",
  )
  args = parser.parse_args()

  LOCAL = args.local
  if LOCAL:
    print("Running locally: the test resources go to resources_test/, nothing is written to LaminDB")
    return
  connect(args.instance)
  if INSTANCE == PRODUCTION:
    check_release_checkout()
  track(Path(script).resolve().relative_to(REPO_ROOT).as_posix())


def finish_test_resources():
  if not LOCAL:
    ln.finish()


def check_release_checkout():
  """Make sure the checkout is a commit of a release branch without changes to tracked files.

  A release build pulls Docker images tagged with its version, which stay put; those of
  build/main, or of a local build, change.
  """
  commit = git("rev-parse", "HEAD")
  branches = [line.strip() for line in git("branch", "-r", "--contains", commit).splitlines()]
  if not any(RELEASE_BRANCH.fullmatch(branch) for branch in branches):
    raise RuntimeError(
      f"Test resources for {PRODUCTION} are made from a release build: check out a commit of a release "
      f"branch (e.g. the tag v1.0.0 on release/1.0.x) instead of {commit[:12]}"
    )
  if git("status", "--porcelain", "--untracked-files=no", "--", ":/", ":(top,exclude).lamin"):
    raise RuntimeError(f"Test resources for {PRODUCTION} are made from a checkout without changes")


def test_resource(path):
  """The local copy of a test resource in `info.test_resources` of `_viash.yaml`.

  `path` is where `scripts/sync_resources.sh` puts it, e.g.
  `resources_test/common/cxg_mouse_pancreas_atlas/dataset.anndata.zarr`. The version in
  `_viash.yaml` is the one that is used, so the test resources of the task are made from the
  version its component tests get. With `--local`, it has to be synced already.
  """
  if LOCAL:
    local = REPO_ROOT / path
    if not local.exists():
      raise FileNotFoundError(f"{path} not found, run scripts/sync_resources.sh first")
    return local

  for resource in (PROJECT_CONFIG.get("info") or {}).get("test_resources") or []:
    dest, uri = resource["dest"].rstrip("/"), LAMIN_URI.fullmatch(resource["path"])
    if uri is None or not (path == dest or path.startswith(f"{dest}/")):
      continue
    other = uri["instance"] != INSTANCE
    if uri["kind"] == "artifact":
      artifact = (ln.Artifact.connect(uri["instance"]) if other else ln.Artifact).get(uri["uid"])
    else:
      collection = (ln.Collection.connect(uri["instance"]) if other else ln.Collection).get(uri["uid"])
      key = resource.get("strip_prefix", "") + path.removeprefix(dest).lstrip("/")
      artifact = collection.artifacts.filter(key=key).one()
    if not other:
      return artifact.cache()
    # tracked as an input, the record of an artifact of another instance would be copied into
    # this one, so its uri is recorded in the parameters of the run instead
    local = artifact.cache(is_run_input=False)
    run = ln.context.run
    run.params = {**(run.params or {}), "test_resources": {**(run.params or {}).get("test_resources", {}), path: resource["path"]}}
    run.save()
    return local
  raise ValueError(f"No lamin:// test resource in _viash.yaml is synced to '{path}'")


def viash_run(component, **args):
  """Run a component of this repository, e.g. `methods/logistic_regression`."""
  cmd = ["viash", "run", f"src/{component}/config.vsh.yaml", "--"]
  for name, value in args.items():
    cmd += [f"--{name}", str(value)]
  subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def store_test_resources(output_dir, files, key, description):
  """Store the files as a collection with `key` (see `save_collection()`), or with `--local` put
  them where `scripts/sync_resources.sh` puts that collection."""
  if not LOCAL:
    return save_collection(output_dir, files, key, description)

  # the `dest` of the collection in `_viash.yaml`, or its key if it is not listed there yet
  resources = (PROJECT_CONFIG.get("info") or {}).get("test_resources") or []
  dests = [resource["dest"] for resource in resources if resource.get("strip_prefix") == f"{key}/"]
  dest = Path(os.path.abspath(REPO_ROOT / (dests[0] if dests else key)))
  root = REPO_ROOT / "resources_test"
  if not dest.is_relative_to(root) or dest == root:
    raise ValueError(f"The collection '{key}' goes to {dest}, which is not a directory in {root}")
  # like the sync, replace what is there, so it holds only the files of this run
  if dest.is_dir() and not dest.is_symlink():
    shutil.rmtree(dest)
  else:
    dest.unlink(missing_ok=True)
  for file in files:
    source, target = Path(output_dir) / file, dest / file
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
      shutil.copytree(source, target)
    else:
      shutil.copy2(source, target)
  print(f"Copied {len(files)} files to {dest}")
  return dest
