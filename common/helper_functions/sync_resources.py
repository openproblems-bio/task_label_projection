# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["pyyaml"]
# ///
"""Download the test resources in `info.test_resources` of `_viash.yaml`.

`lamin://` uris are synced with `lamin_sync.py` of edaro/viash-actions, the same script CI
uses, and `s3://` uris with `aws s3 sync`. The type of a resource is inferred from its uri
if it is not set.

Called by `scripts/sync_resources`, from the root of the task repository.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

LAMIN_SYNC = "https://raw.githubusercontent.com/edaro/viash-actions/7223dd29a5ebefaaedf9234abda73a42b332f203/project/sync-and-cache/lamin_sync.py"
# h5py, a dependency of lamindb, has no wheels for python 3.15 yet
PYTHON = ">=3.10,<3.15"


def sync_s3(resource, args):
  cmd = ["uvx", "--from", "awscli", "aws", "s3", "sync", "--no-sign-request", resource["path"], resource["dest"]]
  if args.delete:
    cmd.append("--delete")
  if args.dryrun:
    cmd.append("--dryrun")
  if args.quiet:
    cmd.append("--quiet")
  for pattern in args.exclude:
    cmd += ["--exclude", pattern]
  subprocess.run(cmd, check=True, env={**os.environ, "AWS_EC2_METADATA_DISABLED": "true"})


def sync_lamin():
  with tempfile.TemporaryDirectory() as tmp:
    manifest = str(Path(tmp) / "manifest.json")
    for command in ["resolve", "sync"]:
      subprocess.run(["uv", "run", "--python", PYTHON, "--script", LAMIN_SYNC, command, manifest], check=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--delete", action="store_true", help="s3 only: delete local files that are not in the bucket")
  parser.add_argument("--dryrun", action="store_true", help="s3 only: show what would be downloaded")
  parser.add_argument("--quiet", action="store_true", help="s3 only: do not list the files being downloaded")
  parser.add_argument("--exclude", action="append", default=[], help="s3 only: skip files matching this pattern")
  args = parser.parse_args()

  # read the test resources, inferring their type from the uri
  config = yaml.safe_load(Path("_viash.yaml").read_text())
  resources = (config.get("info") or {}).get("test_resources") or []
  for resource in resources:
    resource.setdefault("type", resource["path"].split("://")[0])

  unsupported = [r["path"] for r in resources if r["type"] not in ("s3", "lamin")]
  if unsupported:
    sys.exit(f"Error: only s3:// and lamin:// test resources are supported, not {', '.join(unsupported)}")

  # sync the resources
  for resource in resources:
    if resource["type"] == "s3":
      print(f"Syncing '{resource['path']}' to '{resource['dest']}'", flush=True)
      sync_s3(resource, args)
  if any(r["type"] == "lamin" for r in resources):
    sync_lamin()


if __name__ == "__main__":
  main()
