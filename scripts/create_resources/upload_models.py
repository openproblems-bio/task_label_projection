# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["openproblems-common", "huggingface_hub", "gdown"]
#
# [tool.uv.sources]
# openproblems-common = { path = "../../common", editable = true }
# ///
"""Store the models that methods use as artifacts in LaminDB.

Each model is downloaded from where its authors publish it, checked against a pinned commit or
checksum, and stored under the key `models/<model>`: as a folder with the files the methods use,
or as the archive the authors publish (`single_file`). `src/workflows/run_benchmark/main.nf`
passes the `lamin://` uri of the artifact to the methods, so the benchmark keeps working if a
model is removed from its source, and the cluster never has to reach Hugging Face, Google Drive,
Zenodo or figshare.

Run from the root of the repository, on a machine that can reach those sources. Models marked
`manual` come from a source that refuses scripts: the script lists the files to download in a
browser, and checks and stores them when it is run again with the same `--download-dir`:

    uv run scripts/create_resources/upload_models.py [--instance ...] [--models ...] [--download-dir ...] [--dry-run]

Any instance but the default one (`.lamin/current_instance`) needs ALLOW_INSTANCE=1. Upload to
every instance the benchmark runs on, and put the printed uris in `main.nf`.
"""

import argparse
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import lamindb as ln

import lamin_helpers as helpers

# Each model has a source: "huggingface" (files of a repository at a commit), "google_drive" (the
# files of a shared folder) or "url" (files with the url and md5 their source publishes). The md5
# of a Google Drive file is the one of the file that was checked, as Drive publishes none.
MODELS = {
  "scprint": {
    "methods": ["scprint"],
    "source": "huggingface",
    "repo_id": "jkobject/scPRINT",
    "revision": "8e1ad1a1bc40c1fc2f4f1700fe27923eea9a2bed",
    "license": "Apache-2.0",
    # the choices of --model_name
    "files": ["small-v1.ckpt", "medium-v1.5.ckpt", "large-v1.ckpt"],
  },
  "geneformer": {
    "methods": ["geneformer"],
    "source": "huggingface",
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
  "scgpt": {
    "methods": ["scgpt_finetuned", "scgpt_zeroshot"],
    "source": "google_drive",
    # the whole-human model (scGPT_human), linked from https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo
    "folder_id": "1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y",
    "license": "no licence stated for the weights, the code is MIT",
    "files": {
      "args.json": "07d28cf62c2dac56007b927d31345d45",
      "best_model.pt": "9922ec94305126e6e4f9c1575cf493ae",
      "vocab.json": "8efa7f3ca6949e1facdaa47e539e9855",
    },
  },
  "scimilarity": {
    "methods": ["scimilarity", "scimilarity_knn"],
    "source": "url",
    "page": "https://zenodo.org/records/10685499",
    "license": "CC-BY-SA-4.0",
    "single_file": True,
    "files": {
      "model_v1.1.tar.gz": ("https://zenodo.org/records/10685499/files/model_v1.1.tar.gz", "546251b7c435f3b1dbe38e2e420ad57f"),
    },
  },
  "uce": {
    "methods": ["uce"],
    "source": "url",
    # version 5 of "Universal Cell Embedding Model Files", the files UCE downloads in evaluate.py
    # (https://github.com/snap-stanford/UCE), and the 33-layer model, which the method uses
    "page": "https://figshare.com/articles/dataset/24320806/5",
    "license": "no licence stated for the weights, the code is MIT",
    # figshare answers scripts with a bot challenge, so these files are downloaded in a browser
    "manual": True,
    "files": {
      "species_chrom.csv": ("https://figshare.com/ndownloader/files/42706558", "42a9b5871b1ed955fd05414b3ab89081"),
      "species_offsets.pkl": ("https://figshare.com/ndownloader/files/42706555", "ddf9143508857e62607f323b338ff383"),
      "protein_embeddings.tar.gz": ("https://figshare.com/ndownloader/files/42715213", "6756d7fa8348e0f70b5e5b11e324f023"),
      "all_tokens.torch": ("https://figshare.com/ndownloader/files/42706585", "3523ea431c403f95701b6eeb0c30b997"),
      "33l_8ep_1024t_1280.torch": ("https://figshare.com/ndownloader/files/43423236", "eed62d4fe51873c87bcf9660faa07707"),
    },
  },
}


def md5(path):
  digest = hashlib.md5()
  with open(path, "rb") as file:
    while chunk := file.read(2**24):
      digest.update(chunk)
  return digest.hexdigest()


def check_md5(path, expected):
  actual = md5(path)
  if actual != expected:
    raise SystemExit(f"{path} has md5 {actual}, expected {expected}")


def source_of(model):
  """Where the model comes from, for the description of its artifact."""
  if model["source"] == "huggingface":
    return f"{model['repo_id']} on Hugging Face at {model['revision']} (https://huggingface.co/{model['repo_id']})"
  if model["source"] == "google_drive":
    return f"the Google Drive folder https://drive.google.com/drive/folders/{model['folder_id']}"
  return model["page"]


def download(model, folder):
  """Download the files of `model` to `folder`, and check them."""
  if model["source"] == "huggingface":
    from huggingface_hub import snapshot_download

    snapshot_download(model["repo_id"], revision=model["revision"], allow_patterns=model["files"], local_dir=folder)
    missing = [file for file in model["files"] if not (folder / file).is_file()]
    if missing:
      raise SystemExit(f"{model['repo_id']} has no {', '.join(missing)} at {model['revision']}")
  elif model["source"] == "google_drive":
    import gdown

    if not all((folder / file).is_file() for file in model["files"]):
      gdown.download_folder(id=model["folder_id"], output=str(folder), quiet=False)
    for file, expected in model["files"].items():
      check_md5(folder / file, expected)
  elif model.get("manual"):
    missing = [(file, url) for file, (url, _) in model["files"].items() if not (folder / file).is_file()]
    if missing:
      raise SystemExit(
        f"Download these files of {model['page']} in a browser to {folder}/, then run this again:\n"
        + "\n".join(f"  {file}: {url}" for file, url in missing)
      )
    for file, (_, expected) in model["files"].items():
      check_md5(folder / file, expected)
  else:
    folder.mkdir(parents=True, exist_ok=True)
    for file, (url, expected) in model["files"].items():
      path = folder / file
      if not path.is_file() or md5(path) != expected:
        print(f"  downloading {url}", flush=True)
        with urllib.request.urlopen(url) as response, open(path, "wb") as out:
          shutil.copyfileobj(response, out, 2**24)
      check_md5(path, expected)
  return list(model["files"])


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--instance", help=f"the LaminDB instance to store the models in (default: {helpers.DEFAULT_INSTANCE})")
parser.add_argument("--models", type=lambda value: value.split(","), default=list(MODELS), help=f"comma-separated models (default: {','.join(MODELS)})")
parser.add_argument("--download-dir", type=Path, help="where to download the models to (default: a temporary directory)")
parser.add_argument("--dry-run", action="store_true", help="download and check the models, but don't store them")
args = parser.parse_args()

unknown = set(args.models) - set(MODELS)
if unknown:
  parser.error(f"unknown models: {', '.join(sorted(unknown))}")

helpers.connect(args.instance)
if not args.dry_run:
  helpers.track("scripts/create_resources/upload_models.py")

with tempfile.TemporaryDirectory() as tmp:
  download_dir = args.download_dir or Path(tmp)
  for name in args.models:
    model = MODELS[name]
    folder = download_dir / name
    files = download(model, folder)
    size = sum((folder / file).stat().st_size for file in files)
    print(f"{name}: {len(files)} files from {source_of(model)}, {size / 1e9:.2f} GB", flush=True)
    if args.dry_run:
      continue

    description = f"Model files of {name}, used by {', '.join(model['methods'])}: {source_of(model)} ({model['license']})"
    if model.get("single_file"):
      [file] = files
      artifact = helpers.save_artifact(folder / file, f"models/{name}/{file}", description)
    else:
      # store only the files of the model, not what the download leaves in the folder
      upload = download_dir / f"{name}_upload"
      for file in files:
        (upload / file).parent.mkdir(parents=True, exist_ok=True)
        (upload / file).unlink(missing_ok=True)
        (upload / file).hardlink_to(folder / file)
      artifact = helpers.save_artifact(upload, f"models/{name}", description)
    print(f"  {helpers.artifact_uri(artifact)}", flush=True)

if not args.dry_run:
  ln.finish()
