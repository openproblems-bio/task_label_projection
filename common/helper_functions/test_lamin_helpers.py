"""Tests of lamin_helpers.py, on a task repository made for the test and without LaminDB.

Run from the root of this repository:

    uv run --with pytest --with pyyaml pytest helper_functions
"""

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

MODULE = Path(__file__).with_name("lamin_helpers.py")
STAGING = "openproblems-bio/openproblems-staging"
PRODUCTION = "openproblems-bio/openproblems"
REPO_URL = "https://github.com/openproblems-bio/task_x"

TEST_RESOURCES = [
  {
    "path": f"lamin://{PRODUCTION}/artifact/AAAAAAAAAAAAAAAA0000",
    "dest": "resources_test/common/pancreas/dataset.anndata.zarr",
  },
  {
    "path": f"lamin://{STAGING}/collection/BBBBBBBBBBBBBBBB0000",
    "dest": "resources_test/task_x/pancreas",
    "strip_prefix": "resources_test/task_x/pancreas/",
  },
]


def git(repo, *args):
  result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
  return result.stdout.strip()


def commit(repo, version):
  """Commit a `_viash.yaml` with this version, return the commit."""
  config = {
    "name": "task_x",
    "organization": "openproblems-bio",
    "version": version,
    "links": {"repository": REPO_URL},
    "info": {"test_resources": TEST_RESOURCES},
  }
  (repo / "_viash.yaml").write_text(yaml.safe_dump(config))
  git(repo, "add", "-A")
  git(repo, "commit", "-q", "-m", f"version {version}")
  return git(repo, "rev-parse", "HEAD")


def fake_lamindb(instance):
  """A stand-in for lamindb that is connected to `instance`; a test adds the registries it needs."""
  ln = types.ModuleType("lamindb")
  ln.setup = SimpleNamespace(settings=SimpleNamespace(instance=SimpleNamespace(slug=instance)))
  ln.connect = lambda slug: setattr(ln.setup.settings.instance, "slug", slug)
  return ln


class Transform:
  """A stand-in for ln.Transform that keeps what was saved.

  Like LaminDB does for a transform without source code, it gives the latest transform of a
  key back instead of a new version, unless it is told which transform the new one revises.
  """

  saved = []

  def __init__(self, revises=None, **fields):
    latest = Transform.filter(key=fields["key"], is_latest=True).first()
    if latest is not None and revises is None:
      self.__dict__.update(latest.__dict__)
      return
    self.__dict__.update(fields, revises=revises, is_latest=True)
    self.uid = f"transform{len(Transform.saved)}"
    self.projects = SimpleNamespace(add=lambda project: None)

  def save(self):
    if all(t.uid != self.uid for t in Transform.saved):
      if self.revises is not None:
        self.revises.is_latest = False
      Transform.saved.append(self)
    return self

  @classmethod
  def filter(cls, **fields):
    found = [t for t in cls.saved if all(getattr(t, name) == value for name, value in fields.items())]
    return SimpleNamespace(first=lambda: found[0] if found else None)


class Project:
  def __init__(self, **fields):
    self.__dict__.update(fields)

  def save(self):
    return self

  @classmethod
  def filter(cls, name):
    return SimpleNamespace(one_or_none=lambda: None)


class Artifact:
  """A stand-in for ln.Artifact that keeps what was saved, with the path of a file as its content.

  Like LaminDB, it gives a saved artifact with the same content back instead of a new one,
  whatever its key or space, unless it is told to skip that lookup.
  """

  saved = []

  def __init__(self, path, skip_hash_lookup=False, **fields):
    same = [] if skip_hash_lookup else [a for a in Artifact.saved if a.hash == str(path)]
    if same:
      self.__dict__.update(same[0].__dict__)
      return
    self.__dict__.update(fields, hash=str(path), uid=f"artifact{len(Artifact.saved)}")

  def save(self):
    if all(a.uid != self.uid for a in Artifact.saved):
      Artifact.saved.append(self)
    return self

  @classmethod
  def filter(cls, **fields):
    found = [a for a in cls.saved if all(getattr(a, name) == value for name, value in fields.items())]
    return SimpleNamespace(first=lambda: found[0] if found else None)


class Collection:
  """A stand-in for ln.Collection that keeps what was saved, with the contents of its artifacts as its content."""

  saved = []

  def __init__(self, artifacts, **fields):
    ids = [artifact.id for artifact in artifacts]
    self.__dict__.update(fields, hash=str(sorted(artifact.hash for artifact in artifacts)))
    self.uid = f"collection{len(Collection.saved)}"
    self.artifacts = SimpleNamespace(values_list=lambda *args, **kwargs: ids)

  def save(self):
    Collection.saved.append(self)
    return self

  @classmethod
  def filter(cls, **fields):
    return Found(c for c in cls.saved if all(getattr(c, name) == value for name, value in fields.items()))


class Found(list):
  def first(self):
    return self[0] if self else None


def load():
  """Load lamin_helpers in the repository of the current directory."""
  spec = importlib.util.spec_from_file_location("lamin_helpers", MODULE)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@pytest.fixture
def helpers(tmp_path, monkeypatch):
  """lamin_helpers, loaded in a clone of a task repository with a build branch and a release."""
  # keep the settings of the person running the tests, such as signing, out of the test repositories
  for name, value in {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
  }.items():
    monkeypatch.setenv(name, value)
  monkeypatch.delenv("ALLOW_INSTANCE", raising=False)

  origin = tmp_path / "origin"
  origin.mkdir()
  git(origin, "init", "-q", "-b", "main")
  (origin / ".lamin").mkdir()
  (origin / ".lamin/current_instance").write_text(STAGING)
  configs = origin / "common/nextflow_helpers"
  configs.mkdir(parents=True)
  (configs / "labels_denbi.config").write_text("// labels\n")
  (configs / "lamin_denbi.config").write_text("// lamin\n")
  commits = {"main": commit(origin, "dev")}
  # like the branches the Build workflow deploys to, these share no history with main
  git(origin, "checkout", "-q", "--orphan", "build/main")
  commits["build/main"] = commit(origin, "build_main")
  git(origin, "checkout", "-q", "--orphan", "release/1.0.x")
  commits["v1.0.0"] = commit(origin, "1.0.0")
  git(origin, "tag", "v1.0.0")
  git(origin, "tag", "-a", "-m", "the same release", "v1.0.0-annotated")
  git(origin, "checkout", "-q", "main")

  repo = tmp_path / "task_x"
  git(tmp_path, "clone", "-q", str(origin), str(repo))
  monkeypatch.chdir(repo)

  Transform.saved = []
  Artifact.saved = []
  Collection.saved = []
  ln = fake_lamindb(STAGING)
  ln.Transform = Transform
  ln.Project = Project
  ln.Artifact = Artifact
  ln.Collection = Collection
  monkeypatch.setitem(sys.modules, "lamindb", ln)
  module = load()
  module.test = SimpleNamespace(repo=repo, commits=commits, ln=ln)
  return module


def to_production(helpers, monkeypatch):
  monkeypatch.setenv("ALLOW_INSTANCE", "1")
  helpers.connect(PRODUCTION)


def in_space(helpers, monkeypatch):
  """Give the task a space, return its record in the instance."""
  space = SimpleNamespace(name="Task X", uid="space1")
  monkeypatch.setattr(helpers, "SPACE", space.name)
  helpers.test.ln.Space = SimpleNamespace(get=lambda name: {space.name: space}[name])
  return space


# --- instances and revisions ---


def test_reads_the_task_and_its_default_instance(helpers):
  assert helpers.TASK == "task_x"
  assert helpers.REPO_URL == REPO_URL
  assert helpers.DEFAULT_INSTANCE == helpers.INSTANCE == STAGING


def test_another_instance_needs_allow_instance(helpers, monkeypatch):
  with pytest.raises(ValueError, match="ALLOW_INSTANCE"):
    helpers.connect(PRODUCTION)
  assert helpers.INSTANCE == STAGING

  to_production(helpers, monkeypatch)
  assert helpers.INSTANCE == PRODUCTION
  assert helpers.test.ln.setup.settings.instance.slug == PRODUCTION


def test_check_instance_notices_another_connection(helpers):
  helpers.check_instance()
  helpers.test.ln.connect(PRODUCTION)
  with pytest.raises(RuntimeError, match="instead of"):
    helpers.check_instance()


@pytest.mark.parametrize(
  ("version", "release", "dataset_version"),
  [
    ("1.2.3", "v1.2", "v1.2"),
    ("1.2.3-rc4", "v1.2", "v1.2"),
    ("build_main", None, "dev"),
    ("dev", None, "dev"),
    ("1.2", None, "dev"),
  ],
)
def test_revision_release(helpers, version, release, dataset_version):
  revision = helpers.Revision(name="x", commit="c", version=version)
  assert revision.release == release
  assert revision.dataset_version == dataset_version
  assert helpers.dataset_version(revision) == dataset_version
  assert helpers.dataset_version(revision, test=True) == "test"


def test_checkout_looks_up_a_branch_and_a_tag(helpers):
  branch = helpers.checkout("build/main")
  assert (branch.commit, branch.version, branch.release) == (helpers.test.commits["build/main"], "build_main", None)
  tag = helpers.checkout("v1.0.0")
  assert (tag.commit, tag.version, tag.release) == (helpers.test.commits["v1.0.0"], "1.0.0", "v1.0")
  # the commit of an annotated tag, not the tag object
  assert helpers.checkout("v1.0.0-annotated").commit == helpers.test.commits["v1.0.0"]


def test_production_only_takes_a_release(helpers, monkeypatch):
  to_production(helpers, monkeypatch)
  with pytest.raises(ValueError, match="Only a release"):
    helpers.checkout("build/main")
  assert helpers.checkout("v1.0.0").release == "v1.0"


def test_production_takes_a_release_also_when_it_is_the_default(helpers, monkeypatch):
  monkeypatch.setattr(helpers, "DEFAULT_INSTANCE", PRODUCTION)
  helpers.connect(PRODUCTION)
  with pytest.raises(ValueError, match="Only a release"):
    helpers.checkout("build/main")


def test_setup_refuses_a_test_run_on_production(helpers, monkeypatch):
  monkeypatch.setenv("ALLOW_INSTANCE", "1")
  args = helpers.make_parser("x").parse_args(["--test", "--instance", PRODUCTION, "--revision", "v1.0.0"])
  with pytest.raises(ValueError, match="Test runs"):
    helpers.setup(args)

  args = helpers.make_parser("x").parse_args(["--test"])
  assert helpers.setup(args).name == "build/main"


# --- launching ---


def test_pipeline_transform_versions(helpers):
  release = helpers.Revision(name="v1.0.0", commit="a" * 40, version="1.0.0")
  branch = helpers.Revision(name="build/main", commit="b" * 40, version="build_main")
  long_branch = helpers.Revision(name="build/feature/a-rather-long-branch-name", commit="c" * 40, version="x")

  assert helpers.pipeline_transform("run_benchmark", release).version_tag == "v1.0.0"
  assert helpers.pipeline_transform("run_benchmark", branch).version_tag == "build/main@bbbbbbb"
  assert helpers.pipeline_transform("run_benchmark", long_branch).version_tag == "c" * 12
  assert all(len(t.version_tag) <= helpers.MAX_VERSION_LENGTH for t in Transform.saved)

  transform = Transform.saved[1]
  assert transform.key == f"{REPO_URL}:target/nextflow/workflows/run_benchmark/main.nf"
  assert transform.reference == f"{REPO_URL}/tree/{'b' * 40}"
  assert transform.kind == "pipeline"


def test_pipeline_transform_is_made_once(helpers):
  revision = helpers.Revision(name="build/main", commit="b" * 40, version="build_main")
  assert helpers.pipeline_transform("run_benchmark", revision, create=False) is None
  assert Transform.saved == []

  first = helpers.pipeline_transform("run_benchmark", revision)
  assert helpers.pipeline_transform("run_benchmark", revision) is first
  assert helpers.pipeline_transform("process_datasets", revision) is not first
  assert len(Transform.saved) == 2


def test_pipeline_transform_of_a_moved_branch(helpers):
  before = helpers.Revision(name="build/main", commit="b" * 40, version="build_main")
  after = helpers.Revision(name="build/main", commit="c" * 40, version="build_main")

  first = helpers.pipeline_transform("run_benchmark", before)
  second = helpers.pipeline_transform("run_benchmark", after)

  # a new version of the same transform, not the one of the commit before
  assert second.uid != first.uid
  assert second.version_tag == "build/main@ccccccc"
  assert second.reference == f"{REPO_URL}/tree/{'c' * 40}"
  assert second.revises is first
  assert helpers.pipeline_transform("run_benchmark", before) is first


def launched(
  helpers, monkeypatch, tmp_path, workflow="run_benchmark", secrets=("LAMIN_BOT_API_KEY",), version="build_main", **kwargs
):
  """Launch a workflow with the commands recorded instead of run, return (commands, config, params).

  `secrets` are those of the Seqera workspace.
  """
  work_dir = tmp_path / "launch"
  work_dir.mkdir()
  monkeypatch.setattr(helpers.tempfile, "mkdtemp", lambda: str(work_dir))
  monkeypatch.setattr(helpers, "workspace_secrets", lambda dry_run=False: list(secrets))
  commands = []
  monkeypatch.setattr(helpers.subprocess, "run", lambda command, **_: commands.append(command))
  revision = helpers.Revision(name="build/main", commit="b" * 40, version=version)
  helpers.launch(workflow, {"param_list": [{"id": "a"}]}, "task_x/runs/run_1", revision, labels="task_x,full", **kwargs)
  return commands, (work_dir / "nextflow.config").read_text(), yaml.safe_load((work_dir / "params.yaml").read_text())


def test_launch_by_commit_with_its_transform(helpers, monkeypatch, tmp_path):
  commands, config, params = launched(helpers, monkeypatch, tmp_path)

  [command] = commands
  assert command[:3] == ["tw", "launch", REPO_URL]
  # by commit, which only nf-lamin can track with a transform made beforehand
  assert command[command.index("--revision") + 1] == "b" * 40
  assert command[command.index("--main-script") + 1] == "target/nextflow/workflows/run_benchmark/main.nf"
  [transform] = Transform.saved
  assert f"lamin {{ instance = '{STAGING}'; transform_uid = '{transform.uid}' }}" in config
  assert config.startswith("// labels\n\n// lamin\n")
  assert params == {"param_list": [{"id": "a"}], "publish_dir": f"lamin://{STAGING}?prefix=task_x/runs/run_1"}


def test_launch_a_component(helpers, monkeypatch, tmp_path):
  [command], _, _ = launched(helpers, monkeypatch, tmp_path, workflow="dataset_simulators/dyngen")

  assert command[command.index("--main-script") + 1] == "target/nextflow/dataset_simulators/dyngen/main.nf"
  [transform] = Transform.saved
  assert transform.key == f"{REPO_URL}:target/nextflow/dataset_simulators/dyngen/main.nf"


@pytest.mark.parametrize(
  "secrets, passed",
  [
    (["LAMIN_BOT_API_KEY"], "LAMIN_BOT_API_KEY"),
    (["HF_TOKEN", "LAMIN_BOT_API_KEY"], "LAMIN_BOT_API_KEY,HF_TOKEN"),
  ],
)
def test_launch_passes_hf_token_only_when_the_workspace_has_it(helpers, monkeypatch, tmp_path, secrets, passed):
  [command], _, _ = launched(helpers, monkeypatch, tmp_path, secrets=secrets)
  assert command[command.index("--workspace-secrets") + 1] == passed


@pytest.mark.parametrize("version, pulls", [("build_main", True), ("1.0.0", False), ("1.0.0-rc1", False)])
def test_branch_build_pulls_its_images_again(helpers, monkeypatch, tmp_path, version, pulls):
  # a branch build pushes its images again under the same tag, a release under its version
  _, config, _ = launched(helpers, monkeypatch, tmp_path, version=version)
  assert ("docker { runOptions = '--pull=always' }" in config) == pulls


def test_workspace_secrets(helpers, monkeypatch):
  calls = []

  def run(command, **_):
    calls.append(command)
    return subprocess.CompletedProcess(command, 0, stdout='{"workspaceRef": "x", "secrets": [{"name": "HF_TOKEN"}, {"name": "LAMIN_BOT_API_KEY"}]}')

  monkeypatch.setattr(helpers.subprocess, "run", run)
  assert helpers.workspace_secrets() == ["HF_TOKEN", "LAMIN_BOT_API_KEY"]
  assert calls == [["tw", "-o", "json", "secrets", "list", "--workspace", helpers.SEQERA_WORKSPACE]]


def test_workspace_secrets_without_tw(helpers, monkeypatch):
  def run(command, **_):
    raise FileNotFoundError(command[0])

  monkeypatch.setattr(helpers.subprocess, "run", run)
  # a dry run goes on without them, a launch needs them
  assert helpers.workspace_secrets(dry_run=True) == []
  with pytest.raises(FileNotFoundError):
    helpers.workspace_secrets()


def test_dry_run_launches_and_makes_nothing(helpers, monkeypatch, tmp_path):
  commands, config, _ = launched(helpers, monkeypatch, tmp_path, dry_run=True)
  assert commands == []
  assert Transform.saved == []
  assert "transform_uid = '<not made yet>'" in config


# --- the space of a task ---


def test_reads_the_space_of_the_task(helpers):
  # the instance, which has no spaces here, is not asked for one
  assert helpers.SPACE is None
  assert helpers.get_space() is None

  config = helpers.test.repo / "_viash.yaml"
  config.write_text(yaml.safe_dump({**yaml.safe_load(config.read_text()), "info": {"lamin_space": "Task X"}}))
  assert load().SPACE == "Task X"


def test_space_is_looked_up_in_the_chosen_instance(helpers, monkeypatch):
  space = in_space(helpers, monkeypatch)
  assert helpers.get_space() is space

  helpers.test.ln.connect(PRODUCTION)
  with pytest.raises(RuntimeError, match="instead of"):
    helpers.get_space()


def test_track_in_the_space_of_the_task(helpers, monkeypatch):
  tracked = []
  ln = helpers.test.ln
  ln.track = lambda **kwargs: tracked.append(kwargs)
  ln.context = SimpleNamespace(transform=SimpleNamespace(save=lambda: None))

  helpers.track("scripts/x.py")
  space = in_space(helpers, monkeypatch)
  helpers.track("scripts/x.py")

  assert [run["space"] for run in tracked] == [None, space]
  assert tracked[1]["key"] == "task_x/scripts/x.py"
  # a project that is made for the run is in the space as well
  assert tracked[1]["project"].space is space


def test_launch_in_the_space_of_the_task(helpers, monkeypatch, tmp_path):
  space = in_space(helpers, monkeypatch)
  _, config, params = launched(helpers, monkeypatch, tmp_path)

  [transform] = Transform.saved
  assert transform.space is space
  # the space of the run, and of the storage location the outputs are published to
  assert f"lamin {{ instance = '{STAGING}'; transform_uid = '{transform.uid}'; space_uid = 'space1' }}" in config
  assert params["publish_dir"] == f"lamin://{STAGING}?space=space1&prefix=task_x/runs/run_1"


def test_save_artifact_with_the_same_content(helpers, monkeypatch):
  first = helpers.save_artifact("a.txt", "x/a.txt", "a")
  assert helpers.save_artifact("a.txt", "x/a.txt", "a").uid == first.uid
  # under another key it is another artifact, as LaminDB would give the first one back
  other = helpers.save_artifact("a.txt", "y/a.txt", "a")
  assert (other.key, first.key) == ("y/a.txt", "x/a.txt")

  # and so it is in the space of the task, when the content is already outside of it
  space = in_space(helpers, monkeypatch)
  moved = helpers.save_artifact("a.txt", "x/a.txt", "a")
  assert moved.uid not in (first.uid, other.uid)
  assert (moved.key, moved.space) == ("x/a.txt", space)
  assert helpers.save_artifact("a.txt", "x/a.txt", "a").uid == moved.uid
  assert len(Artifact.saved) == 3


def test_collect_in_the_space_of_the_task(helpers, monkeypatch):
  key = "task_x/datasets/dev"
  outside = [SimpleNamespace(id=1, hash="a"), SimpleNamespace(id=2, hash="b")]
  first = helpers.collect(outside, key, "x")
  assert first.space is None
  assert helpers.collect(outside[::-1], key, "x") is first

  # the same content in other artifacts, here those of the space: saved as a second
  # collection, LaminDB would add them to the first one and give that back
  space = in_space(helpers, monkeypatch)
  inside = [SimpleNamespace(id=3, hash="a"), SimpleNamespace(id=4, hash="b")]
  with pytest.raises(RuntimeError, match="collection0 has the key 'task_x/datasets/dev' and the same content"):
    helpers.collect(inside, key, "x")
  assert Collection.saved == [first]

  # once the first one is deleted, or with other content
  changed = helpers.collect([*inside, SimpleNamespace(id=5, hash="c")], key, "x")
  assert (changed.key, changed.space) == (key, space)
  Collection.saved = []
  assert helpers.collect(inside, key, "x").space is space


# --- datasets ---


def artifact(key, uid):
  return SimpleNamespace(key=key, uid=uid)


def test_find_datasets(helpers):
  queries = []
  artifacts = [
    artifact("datasets/scrnaseq/cellxgene_census/hlca/dataset.anndata.zarr", "uid1"),
    artifact("datasets/scrnaseq/cellxgene_census/hlca/raw.anndata.zarr", "uid2"),
    artifact("datasets/scrnaseq/openproblems_op3/dataset.anndata.zarr", "uid3"),
  ]
  helpers.test.ln.Artifact = SimpleNamespace(filter=lambda **query: queries.append(query) or artifacts)

  datasets = helpers.find_datasets(r"datasets/scrnaseq/(?P<id>.+)/dataset\.anndata\.zarr")
  assert datasets == {
    "cellxgene_census/hlca": f"lamin://{STAGING}/artifact/uid1",
    "openproblems_op3": f"lamin://{STAGING}/artifact/uid3",
  }
  assert queries == [{"key__startswith": "datasets/scrnaseq/", "is_latest": True}]


INPUTS = {"input_train": "train.anndata.zarr", "input_solution": "solution.anndata.zarr"}


def test_datasets_of_a_collection(helpers):
  key = "task_x/datasets/v1.0"
  collection = SimpleNamespace(
    key=key,
    ordered_artifacts=[
      artifact(f"{key}/source/a/train.anndata.zarr", "uid1"),
      artifact(f"{key}/source/a/solution.anndata.zarr", "uid2"),
      artifact(f"{key}/source/a/test.anndata.zarr", "uid3"),
      # misses its solution
      artifact(f"{key}/b/train.anndata.zarr", "uid4"),
    ],
  )
  assert helpers.datasets_of(collection, INPUTS) == {
    "source/a": {
      "input_train": f"lamin://{STAGING}/artifact/uid1",
      "input_solution": f"lamin://{STAGING}/artifact/uid2",
    }
  }


def test_datasets_of_a_single_dataset(helpers):
  key = "resources_test/task_x/pancreas"
  collection = SimpleNamespace(
    key=key,
    ordered_artifacts=[artifact(f"{key}/train.anndata.zarr", "uid1"), artifact(f"{key}/solution.anndata.zarr", "uid2")],
  )
  assert list(helpers.datasets_of(collection, INPUTS)) == ["pancreas"]


def test_longest_key(helpers):
  configs = [
    {"namespace": "methods", "name": "knn", "info": {"variants": {"a_long_paramset": {}}}},
    {"namespace": "control_methods", "name": "true_labels", "info": None},
    {"namespace": "metrics", "name": "accuracy"},
    {"namespace": "metrics", "name": "f1"},
  ]
  key = helpers.longest_key("task_x/runs/run_1", ["a", "source/dataset"], configs, "prediction.anndata.zarr")
  assert key == "task_x/runs/run_1/source/dataset/true_labels/a_long_paramset/accuracy/prediction.anndata.zarr"

  helpers.check_key_length(key)
  with pytest.raises(ValueError, match="characters long"):
    helpers.check_key_length("x" * (helpers.MAX_KEY_LENGTH - helpers.ZARR_PATH_LENGTH + 1))


# --- test resources ---


def test_release_checkout(helpers):
  repo = helpers.test.repo
  with pytest.raises(RuntimeError, match="release build"):
    helpers.check_release_checkout()

  git(repo, "checkout", "-q", "v1.0.0")
  helpers.check_release_checkout()

  # pointing .lamin at production is how a checkout writes there
  (repo / ".lamin/current_instance").write_text(PRODUCTION)
  helpers.check_release_checkout()

  (repo / "_viash.yaml").write_text("name: changed\n")
  with pytest.raises(RuntimeError, match="without changes"):
    helpers.check_release_checkout()


def test_local_test_resource_has_to_be_synced(helpers, monkeypatch):
  monkeypatch.setattr(helpers, "LOCAL", True)
  path = "resources_test/common/pancreas/dataset.anndata.zarr"
  with pytest.raises(FileNotFoundError, match="sync_resources"):
    helpers.test_resource(path)

  (helpers.test.repo / path).mkdir(parents=True)
  assert helpers.test_resource(path) == helpers.test.repo / path


def cached(path, calls):
  """An artifact that records how it was cached."""
  return SimpleNamespace(cache=lambda **kwargs: calls.append(kwargs) or path)


def test_test_resource_of_another_instance_is_no_run_input(helpers):
  calls, connected = [], []
  run = SimpleNamespace(params=None, save=lambda: None)
  ln = helpers.test.ln
  ln.context = SimpleNamespace(run=run)
  ln.Artifact = SimpleNamespace(
    connect=lambda instance: connected.append(instance)
    or SimpleNamespace(get=lambda uid: cached(f"/cache/{uid}", calls))
  )

  path = "resources_test/common/pancreas/dataset.anndata.zarr"
  assert helpers.test_resource(path) == "/cache/AAAAAAAAAAAAAAAA0000"
  assert connected == [PRODUCTION]
  assert calls == [{"is_run_input": False}]
  assert run.params == {"test_resources": {path: f"lamin://{PRODUCTION}/artifact/AAAAAAAAAAAAAAAA0000"}}


def test_test_resource_in_a_collection_of_this_instance(helpers):
  calls, keys = [], []
  artifacts = SimpleNamespace(
    filter=lambda key: keys.append(key) or SimpleNamespace(one=lambda: cached("/cache/train", calls))
  )
  helpers.test.ln.Collection = SimpleNamespace(get=lambda uid: SimpleNamespace(artifacts=artifacts))

  assert helpers.test_resource("resources_test/task_x/pancreas/train.anndata.zarr") == "/cache/train"
  assert keys == ["resources_test/task_x/pancreas/train.anndata.zarr"]
  # tracked as an input of the run
  assert calls == [{}]

  with pytest.raises(ValueError, match="No lamin:// test resource"):
    helpers.test_resource("resources_test/other/file")


def test_store_test_resources_locally(helpers, monkeypatch, tmp_path):
  monkeypatch.setattr(helpers, "LOCAL", True)
  output = tmp_path / "output"
  (output / "train.anndata.zarr").mkdir(parents=True)
  (output / "train.anndata.zarr/zarr.json").write_text("{}")
  (output / "score.json").write_text("{}")
  files = ["train.anndata.zarr", "score.json"]

  # where the collection is synced to, with what was there before removed
  dest = helpers.test.repo / "resources_test/task_x/pancreas"
  (dest / "old").mkdir(parents=True)
  assert helpers.store_test_resources(output, files, "resources_test/task_x/pancreas", "x") == dest
  assert sorted(path.name for path in dest.iterdir()) == ["score.json", "train.anndata.zarr"]
  assert (dest / "train.anndata.zarr/zarr.json").exists()

  # a collection that is not in _viash.yaml yet goes to its key
  new = helpers.store_test_resources(output, files, "resources_test/task_x/new", "x")
  assert new == helpers.test.repo / "resources_test/task_x/new"

  with pytest.raises(ValueError, match="not a directory in"):
    helpers.store_test_resources(output, files, "elsewhere/task_x", "x")
