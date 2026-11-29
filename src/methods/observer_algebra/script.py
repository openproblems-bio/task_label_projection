"""OpenProblems.bio `task_label_projection` method: Strictly Pure Raw-Counts Observer Algebra (`multiobserver`).

Enforces the Raw-Data Axiom (WE CANNOT CHANGE THE DATA, WE DO NOT KNOW WHAT IS NOISE):
  1. Drops all normalized/PCA variants (`layers["normalized"]`, `obsm["X_pca"]`, HVG subsets) and reads
     100% unmodified raw `layers["counts"]` across ALL genes directly (`max_dim=None`, zero `sklearn`).
  2. Partitions ALL raw genes into M = 3 disjoint, non-overlapping gene observers (`0::3`, `1::3`, `2::3`)
     wrapped in explicit `Log1p` sensor units from `project.toml` (`--profile best`) or `project.strict.toml`
     (`--profile strict`) via one-time O(nnz) CSR ingest with `max_dim=None` (zero SVD/PCA truncation).
  3. Fits `multiobserver.HarmonicClassificationMultiObserver(joint=True, harmonics="auto", max_dim=None)`
     with native hierarchical `groups=batch`, optionally persists `.save_npz()`, and predicts directly on
     `input_test` via `.predict(views_te, groups=b_te)`.

Supports both official Viash execution and standalone CLI:
    python script.py --input_train train.h5ad --input_test test.h5ad --output prediction.h5ad
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from multiobserver import HarmonicClassificationMultiObserver, Linear, Log1p, Observer

## VIASH START
par = {
    "input_train": "resources_test/task_label_projection/cxg_immune_cell_atlas/train.h5ad",
    "input_test": "resources_test/task_label_projection/cxg_immune_cell_atlas/test.h5ad",
    "output": "output.h5ad",
    "output_model": "",
    "n_panels": 3,
    "k_candidates": None,
    "n_iter": 35,
    "class_weight": "empirical",
    "profile": "best",
    "device": "auto",
}
meta = {"name": "observer_algebra", "resources_dir": str(Path(__file__).resolve().parent)}
## VIASH END

RES_DIR = Path(meta.get("resources_dir", Path(__file__).resolve().parent))


def _load_project_toml(profile: str = "best") -> dict:
    fname = "project.strict.toml" if str(profile).strip().lower() == "strict" else "project.toml"
    p = RES_DIR / fname
    if not p.is_file():
        p = RES_DIR / "project.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _build_unit_from_spec(ospec: dict, default_label: str = "counts") -> Linear | Log1p:
    u = str(ospec.get("unit", "log1p")).strip().lower()
    sp_pol = str(ospec.get("scale_policy", "per_channel"))
    ep_pol = str(ospec.get("exposure", "row_sum"))
    return Log1p(default_label, scale_policy=sp_pol, exposure=ep_pol) if u == "log1p" else Linear(default_label, scale_policy=sp_pol, exposure=ep_pol)


def _override_par_from_cli(defaults: dict) -> dict:
    if len(sys.argv) <= 1:
        return defaults
    p = argparse.ArgumentParser(description="OpenProblems task_label_projection: Pure Raw-Counts Observer Algebra")
    p.add_argument("--input_train", default=defaults["input_train"])
    p.add_argument("--input_test", default=defaults["input_test"])
    p.add_argument("--output", default=defaults["output"])
    p.add_argument("--seed", type=int, default=int(defaults.get("seed") or 0))
    p.add_argument("--output_model", default=str(defaults.get("output_model") or ""))
    p.add_argument("--n_panels", type=int, default=int(defaults["n_panels"]))
    p.add_argument("--k_candidates", type=int, nargs="*", default=list(defaults.get("k_candidates") or []))
    p.add_argument("--n_iter", type=int, default=int(defaults["n_iter"]))
    p.add_argument(
        "--class_weight",
        choices=["empirical", "balanced"],
        default=str(defaults.get("class_weight", "empirical")),
    )
    p.add_argument("--profile", choices=["best", "strict"], default=str(defaults.get("profile", "best")))
    p.add_argument("--device", default=str(defaults.get("device", "auto")))
    args = p.parse_args()
    out = dict(defaults)
    out.update(
        {
            "input_train": args.input_train,
            "input_test": args.input_test,
            "output": args.output,
            "output_model": args.output_model,
            "n_panels": args.n_panels,
            "k_candidates": args.k_candidates,
            "n_iter": args.n_iter,
            "class_weight": args.class_weight,
            "profile": args.profile,
            "device": args.device,
        }
    )
    return out


def _get_raw_counts(adata: ad.AnnData) -> sp.csr_matrix:
    """Extract unmodified raw `layers['counts']` (dropping any normalized variants)."""
    if "counts" in adata.layers:
        mat = adata.layers["counts"]
    elif adata.raw is not None and adata.raw.X is not None and adata.raw.shape == adata.shape:
        mat = adata.raw.X
    elif adata.X is not None:
        mat = adata.X
    else:
        raise KeyError("Expected raw `layers['counts']` in input AnnData (normalized variants are dropped).")
    return mat.tocsr().astype(np.float64) if sp.issparse(mat) else sp.csr_matrix(np.asarray(mat, dtype=np.float64))


def run(cfg: dict, method_name: str) -> None:
    print(
        ">> Loading train.h5ad and test.h5ad (100% unmodified raw layers['counts'], "
        "dropping normalized variants, max_dim=None)...",
        flush=True,
    )
    ad_tr = ad.read_h5ad(cfg["input_train"])
    ad_te = ad.read_h5ad(cfg["input_test"])

    x_tr = _get_raw_counts(ad_tr)
    x_te = _get_raw_counts(ad_te)

    y_tr = ad_tr.obs["label"].astype(str).to_numpy()
    b_tr = ad_tr.obs["batch"].astype(str).to_numpy() if "batch" in ad_tr.obs else None
    b_te = ad_te.obs["batch"].astype(str).to_numpy() if "batch" in ad_te.obs else None

    profile = str(cfg.get("profile", "best")).strip().lower()
    proj = _load_project_toml(profile)
    ospec = (proj.get("observer_specs") or {}).get("GenePanel", {})
    n_tr, n_genes = int(x_tr.shape[0]), int(x_tr.shape[1])
    n_panels = max(2, min(int(cfg["n_panels"]), n_genes))
    unit_spec = _build_unit_from_spec(ospec, "counts")

    print(
        f">> Wrapping ALL {n_genes} raw count channels into {n_panels} disjoint observers "
        f"(profile={profile!r}, N_tr={n_tr}, N_te={x_te.shape[0]}, unit={unit_spec!r}, max_dim=None)...",
        flush=True,
    )
    views_tr = {f"GenePanel_{p_idx + 1}": Observer(x_tr[:, p_idx::n_panels], unit_spec) for p_idx in range(n_panels)}
    views_te = {f"GenePanel_{p_idx + 1}": Observer(x_te[:, p_idx::n_panels], unit_spec) for p_idx in range(n_panels)}

    sum_d = sum(int(w.data.shape[1]) for w in views_tr.values())
    max_d = max(int(w.data.shape[1]) for w in views_tr.values())
    max_k = min(sum_d - max_d, n_tr - 5)
    raw_cands = cfg.get("k_candidates") or (proj.get("openproblems") or {}).get("k_candidates") or []
    k_cands = ([int(k) for k in raw_cands if 1 <= int(k) <= max_k] or None) if raw_cands else None
    use_groups = b_tr is not None and len(np.unique(b_tr)) >= 2
    dev_req = str(cfg.get("device", "auto"))

    print(
        f">> Fitting HarmonicClassificationMultiObserver(joint=True, harmonics='auto', max_dim=None, "
        f"groups={use_groups}, k_candidates={k_cands}, class_weight={cfg.get('class_weight', 'empirical')!r})...",
        flush=True,
    )
    clf_mo = HarmonicClassificationMultiObserver(
        k=None,
        k_candidates=k_cands,
        joint=True,
        harmonics="auto",
        harmonics_candidates=None,
        max_dim=None,
        class_weight=str(cfg.get("class_weight", "empirical")),
        n_iter=int(cfg["n_iter"]),
        device=dev_req,
    ).fit(views_tr, y_tr, groups=b_tr if use_groups else None, allow_monotonic=True)

    out_model = str(cfg.get("output_model") or "").strip()
    if out_model:
        mdl_path = Path(out_model)
        mdl_path.parent.mkdir(parents=True, exist_ok=True)
        clf_mo.save_npz(mdl_path)
        print(f">> Saved pure raw-unit HarmonicClassificationMultiObserver .npz -> {mdl_path}", flush=True)

    print(
        f">> Auto-selected k_={clf_mo.k_} (LOO-R^2={clf_mo.k_cv_scores_.get(clf_mo.k_, float('nan')):.4f}), "
        f"harmonics_={clf_mo.harmonics_} (val_acc={clf_mo.harmonic_loo_r2_.get(clf_mo.harmonics_, float('nan')):.4f})",
        flush=True,
    )
    label_pred = clf_mo.predict(views_te, groups=b_te if use_groups else None)

    output = ad.AnnData(
        obs=pd.DataFrame({"label_pred": label_pred.astype(str)}, index=ad_te.obs.index),
        uns={
            "method_id": str(method_name),
            "dataset_id": str(ad_te.uns.get("dataset_id", ad_tr.uns.get("dataset_id", "unknown"))),
            "normalization_id": str(ad_te.uns.get("normalization_id", ad_tr.uns.get("normalization_id", "counts"))),
        },
    )
    print(f">> Writing predicted labels ({len(label_pred)} cells) -> {cfg['output']}", flush=True)
    output.write_h5ad(cfg["output"], compression="gzip")


if __name__ == "__main__":
    run(_override_par_from_cli(par), meta["name"])
