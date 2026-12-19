# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["openproblems-common", "huggingface_hub"]
#
# [tool.uv.sources]
# openproblems-common = { path = "../../common", editable = true }
# ///
"""Store the models that methods would download from Hugging Face as artifacts in LaminDB.

Hugging Face rate limits the de.NBI cluster, so a method that downloads its model there fails.
Each model is stored as a folder with the files of its Hugging Face repository that the method
uses, at a pinned commit, under the key `models/<method>`. `src/workflows/run_benchmark/main.nf`
passes the `lamin://` uri of that folder as the `--model_dir` of the method, so the benchmark
keeps working if the model is removed from Hugging Face.

Run from the root of the repository, on a machine that can reach Hugging Face:

    uv run scripts/create_resources/upload_models.py [--instance ...] [--download-dir ...] [--dry-run]

Any instance but the default one (`.lamin/current_instance`) needs ALLOW_INSTANCE=1. Upload to
every instance the benchmark runs on, and put the printed uris in `main.nf`.
"""

import argparse
import tempfile
from pathlib import Path

import lamindb as ln
from huggingface_hub import snapshot_download

import lamin_helpers as helpers

# the files of each repository the methods use, at the commit that was checked
MODELS = {
  "scprint": {
    "repo_id": "jkobject/scPRINT",
    "revision": "8e1ad1a1bc40c1fc2f4f1700fe27923eea9a2bed",
    "license": "Apache-2.0",
    # the choices of --model_name
    "files": ["small-v1.ckpt", "medium-v1.5.ckpt", "large-v1.ckpt"],
  },
  "geneformer": {
    "repo_id": "ctheodoris/Geneformer",
    "revision": "1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5",
    "license": "Apache-2.0",
    # the choices of --model, and the gene dictionaries each of them uses
    "files": [
      *(f"{model}/{file}" for model in ["Geneformer-V1-10M", "Geneformer-V2-104M", "Geneformer-V2-316M"] for file in ["config.json", "model.safetensors"]),
      *(f"geneformer/gene_dictionaries_30m/{name}_gc30M.pkl" for name in ["ensembl_mapping_dict", "gene_median_dictionary", "gene_name_id_dict", "token_dictionary"]),
      *(f"geneformer/{name}_gc104M.pkl" for name in ["ensembl_mapping_dict", "gene_median_dictionary", "gene_name_id_dict", "token_dictionary"]),
    ],
  },
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--instance", help=f"the LaminDB instance to store the models in (default: {helpers.DEFAULT_INSTANCE})")
parser.add_argument("--methods", type=lambda value: value.split(","), default=list(MODELS), help="comma-separated methods (default: all)")
parser.add_argument("--download-dir", type=Path, help="where to download the models to (default: a temporary directory)")
parser.add_argument("--dry-run", action="store_true", help="download the models, but don't store them")
args = parser.parse_args()

helpers.connect(args.instance)
if not args.dry_run:
  helpers.track("scripts/create_resources/upload_models.py")

with tempfile.TemporaryDirectory() as tmp:
  download_dir = args.download_dir or Path(tmp)
  for method in args.methods:
    model = MODELS[method]
    folder = download_dir / method
    snapshot_download(model["repo_id"], revision=model["revision"], allow_patterns=model["files"], local_dir=folder)
    missing = [file for file in model["files"] if not (folder / file).is_file()]
    if missing:
      raise SystemExit(f"{model['repo_id']} has no {', '.join(missing)} at {model['revision']}")
    size = sum((folder / file).stat().st_size for file in model["files"])
    print(f"{method}: {len(model['files'])} files of {model['repo_id']}@{model['revision'][:7]}, {size / 1e9:.2f} GB")
    if args.dry_run:
      continue

    # store only the files of the model, not the metadata snapshot_download leaves in the folder
    upload = download_dir / f"{method}_upload"
    for file in model["files"]:
      (upload / file).parent.mkdir(parents=True, exist_ok=True)
      (upload / file).unlink(missing_ok=True)
      (upload / file).hardlink_to(folder / file)
    description = (
      f"Model files of {method}: {model['repo_id']} on Hugging Face at {model['revision']} "
      f"(https://huggingface.co/{model['repo_id']}, {model['license']})"
    )
    artifact = helpers.save_artifact(upload, f"models/{method}", description)
    print(f"  {helpers.artifact_uri(artifact)}")

if not args.dry_run:
  ln.finish()
