"""JointScANVI-Pro (`joint_scanvi_pro`) Viash component for `task_label_projection`."""
from __future__ import annotations

import warnings
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scvi
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

## VIASH START
par = {
    "input_train": "resources_test/task_label_projection/cxg_immune_cell_atlas/train.h5ad",
    "input_test": "resources_test/task_label_projection/cxg_immune_cell_atlas/test.h5ad",
    "output": "output.h5ad",
    "n_latent": 30,
    "n_hidden": 128,
    "n_layers": 2,
    "scvi_epochs": 120,
    "scanvi_epochs": 60,
    "max_extra_markers": 250,
    "smooth_alpha": 0.10,
    "seed": 0,
}
meta = {
    "name": "joint_scanvi_pro",
}
## VIASH END


def _select_hvg_plus_rare_markers(adata_train: ad.AnnData, max_extra: int = 250) -> np.ndarray:
    """Keep all official HVGs (descending hvg_score fallback) plus Welch markers for rare classes."""
    n_vars = adata_train.n_vars
    if "hvg" in adata_train.var.columns and int(adata_train.var["hvg"].sum()) >= 200:
        selected = set(np.where(adata_train.var["hvg"].values.astype(bool))[0].tolist())
    elif "hvg_score" in adata_train.var.columns:
        sc = np.nan_to_num(adata_train.var["hvg_score"].values.astype(np.float64), nan=-1e9)
        selected = set(np.argsort(-sc)[: min(2000, n_vars)].tolist())
    else:
        selected = set(range(min(2000, n_vars)))

    if max_extra <= 0 or len(selected) >= n_vars:
        return np.array(sorted(selected), dtype=np.int64)

    if "normalized" in adata_train.layers:
        X_n = sp.csr_matrix(adata_train.layers["normalized"])
    elif "counts" in adata_train.layers:
        X_n = sp.csr_matrix(adata_train.layers["counts"])
    else:
        X_n = sp.csr_matrix(adata_train.X)

    y = adata_train.obs["label"].astype(str).values
    uniq_y, cnt_y = np.unique(y, return_counts=True)
    rare_classes = [c for c, nc in zip(uniq_y, cnt_y) if 5 <= nc < 150]
    if not rare_classes:
        return np.array(sorted(selected), dtype=np.int64)

    X_sq = X_n.copy()
    X_sq.data = X_sq.data ** 2
    g_mean = np.asarray(X_n.mean(axis=0)).ravel().astype(np.float64)
    g_std = np.sqrt(np.maximum(np.asarray(X_sq.mean(axis=0)).ravel().astype(np.float64) - g_mean ** 2, 1e-6))

    per_c = max(6, min(15, max_extra // max(len(rare_classes), 1)))
    added = 0
    for c in rare_classes:
        c_mean = np.asarray(X_n[y == c].mean(axis=0)).ravel().astype(np.float64)
        z = (c_mean - g_mean) / (g_std + 0.15)
        c_added = 0
        for gi in np.argsort(-z):
            if z[gi] < 2.5 or added >= max_extra or c_added >= per_c:
                break
            if int(gi) not in selected:
                selected.add(int(gi))
                added += 1
                c_added += 1
        if added >= max_extra:
            break
    return np.array(sorted(selected), dtype=np.int64)


def _chunked_cosine_knn(
    Zq: np.ndarray, Zr: np.ndarray, k: int, skip_self: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    Zq32 = np.ascontiguousarray(normalize(Zq.astype(np.float32), norm="l2", axis=1))
    Zr32 = np.ascontiguousarray(normalize(Zr.astype(np.float32), norm="l2", axis=1))
    n_q, n_r = Zq32.shape[0], Zr32.shape[0]
    k_raw = min(k + (1 if skip_self else 0), n_r)
    out_sim = np.empty((n_q, k_raw), dtype=np.float32)
    out_idx = np.empty((n_q, k_raw), dtype=np.int32)
    q_chunk, r_chunk = 2048, 16384

    for qs in range(0, n_q, q_chunk):
        qe = min(n_q, qs + q_chunk)
        qb = Zq32[qs:qe]
        row = np.arange(qe - qs)[:, None]
        best_s, best_i = None, None
        for rs in range(0, n_r, r_chunk):
            re = min(n_r, rs + r_chunk)
            sim = qb @ Zr32[rs:re].T
            kb = min(k_raw, re - rs)
            part = (
                np.argpartition(-sim, kb - 1, axis=1)[:, :kb]
                if kb < re - rs
                else np.broadcast_to(np.arange(re - rs)[None, :], sim.shape)
            )
            s_sub = sim[row, part]
            i_sub = (part + rs).astype(np.int32)
            if best_s is None:
                best_s, best_i = s_sub, i_sub
            else:
                cs = np.hstack([best_s, s_sub])
                ci = np.hstack([best_i, i_sub])
                p2 = np.argpartition(-cs, k_raw - 1, axis=1)[:, :k_raw]
                best_s, best_i = cs[row, p2], ci[row, p2]
        order = np.lexsort((best_i, -best_s))
        out_sim[qs:qe] = best_s[row, order]
        out_idx[qs:qe] = best_i[row, order]

    if skip_self and k_raw > 1:
        self_ids = np.arange(n_q, dtype=np.int32)[:, None]
        keep = out_idx != self_ids
        fin_s = np.empty((n_q, k_raw - 1), dtype=np.float32)
        fin_i = np.empty((n_q, k_raw - 1), dtype=np.int32)
        for i in range(n_q):
            m = keep[i]
            if m.sum() >= k_raw - 1:
                fin_s[i] = out_sim[i, m][: k_raw - 1]
                fin_i[i] = out_idx[i, m][: k_raw - 1]
            else:
                fin_s[i] = out_sim[i, 1:k_raw]
                fin_i[i] = out_idx[i, 1:k_raw]
        return fin_s, fin_i
    return out_sim, out_idx


def _adaptive_knn_probs(Z_ref: np.ndarray, y_ref_idx: np.ndarray, Z_qry: np.ndarray, n_cls: int, k: int = 30) -> np.ndarray:
    ke = min(k, len(Z_ref))
    sim, nb = _chunked_cosine_knn(Z_qry, Z_ref, k=ke, skip_self=False)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    k_bw = min(max(ke // 3, 3), max(ke - 1, 0))
    sig = np.maximum(dist[:, k_bw : k_bw + 1], 0.025)
    w = np.exp(-0.5 * (dist / sig) ** 2).astype(np.float64)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    probs = np.zeros((len(Z_qry), n_cls), dtype=np.float64)
    row_ids = np.repeat(np.arange(len(Z_qry)), ke)
    np.add.at(probs, (row_ids, y_ref_idx[nb].ravel()), w.ravel())
    probs /= np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return probs


def _build_query_smooth_graph(Z_qry: np.ndarray, b_qry: np.ndarray, k: int = 12) -> sp.csr_matrix:
    n = Z_qry.shape[0]
    rows_all, cols_all, vals_all = [], [], []
    for ub in np.unique(b_qry):
        idx = np.where(b_qry == ub)[0]
        m = len(idx)
        if m <= 2:
            rows_all.append(idx)
            cols_all.append(idx)
            vals_all.append(np.ones(m, dtype=np.float32))
            continue
        ke = min(k, m - 1)
        sim, nb = _chunked_cosine_knn(Z_qry[idx], Z_qry[idx], k=ke, skip_self=True)
        dist = np.clip(1.0 - sim, 0.0, 2.0)
        sig = np.maximum(dist[:, min(4, ke - 1) : min(4, ke - 1) + 1], 0.03)
        w = np.exp(-0.5 * (dist / sig) ** 2).astype(np.float32)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)
        rows_all.append(np.repeat(idx, ke))
        cols_all.append(idx[nb].ravel())
        vals_all.append(w.ravel())
    return sp.csr_matrix(
        (np.concatenate(vals_all), (np.concatenate(rows_all), np.concatenate(cols_all))),
        shape=(n, n),
        dtype=np.float32,
    )


def _train_joint_branch(
    X_tr_counts,
    X_te_counts,
    b_tr: np.ndarray,
    y_tr: np.ndarray,
    b_te: np.ndarray,
    classes: np.ndarray,
    dispersion: str,
    n_latent: int,
    n_hidden: int,
    n_layers: int,
    scvi_epochs: int,
    scanvi_epochs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    scvi.settings.seed = seed

    n_tr, n_te = len(y_tr), len(b_te)
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr_idx = np.array([c2i[c] for c in y_tr], dtype=np.int64)

    X_all = sp.vstack([sp.csr_matrix(X_tr_counts), sp.csr_matrix(X_te_counts)], format="csr")
    obs_all = pd.DataFrame(
        {
            "batch": np.concatenate([b_tr, b_te]),
            "label": np.concatenate([y_tr, np.full(n_te, "Unknown", dtype=object)]),
        }
    )
    adata_all = ad.AnnData(X=X_all, obs=obs_all)

    scvi.model.SCVI.setup_anndata(adata_all, batch_key="batch", labels_key="label")
    vae = scvi.model.SCVI(
        adata_all,
        n_latent=n_latent,
        n_hidden=n_hidden,
        n_layers=n_layers,
        dropout_rate=0.2,
        dispersion=dispersion,
        gene_likelihood="nb",
        encode_covariates=True,
        deeply_inject_covariates=True,
        use_layer_norm="both",
        use_batch_norm="none",
    )
    bs = min(256, max(32, (n_tr + n_te) // 4))
    use_es = (n_tr + n_te) >= 100 and scvi_epochs >= 20
    vae.train(
        max_epochs=scvi_epochs,
        batch_size=bs,
        train_size=0.9 if use_es else 1.0,
        early_stopping=use_es,
        early_stopping_patience=15,
        enable_progress_bar=False,
    )

    scanvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
    use_es_anvi = (n_tr + n_te) >= 100 and scanvi_epochs >= 20
    scanvae.train(
        max_epochs=scanvi_epochs,
        batch_size=bs,
        n_samples_per_label=min(100, max(10, n_tr // max(len(classes), 1))),
        train_size=0.9 if use_es_anvi else 1.0,
        early_stopping=use_es_anvi,
        early_stopping_patience=15,
        enable_progress_bar=False,
    )

    qry_idx = np.arange(n_tr, n_tr + n_te)
    soft_df = scanvae.predict(adata_all, indices=qry_idx, soft=True)
    P_scanvi = np.zeros((n_te, len(classes)), dtype=np.float64)
    for j, cname in enumerate(soft_df.columns.astype(str)):
        if cname in c2i:
            P_scanvi[:, c2i[cname]] = soft_df.iloc[:, j].values.astype(np.float64)
    P_scanvi /= np.maximum(P_scanvi.sum(axis=1, keepdims=True), 1e-12)

    Z_all = scanvae.get_latent_representation(adata_all).astype(np.float32)
    Z_ref = normalize(Z_all[:n_tr], norm="l2", axis=1)
    Z_qry = normalize(Z_all[n_tr:], norm="l2", axis=1)

    P_knn = _adaptive_knn_probs(Z_ref, y_tr_idx, Z_qry, n_cls=len(classes), k=30)

    rng = np.random.default_rng(seed)
    keep_idx = []
    for ci in range(len(classes)):
        c_pos = np.where(y_tr_idx == ci)[0]
        if len(c_pos) > 1500:
            c_pos = rng.choice(c_pos, size=1500, replace=False)
        keep_idx.append(c_pos)
    keep_idx = np.concatenate(keep_idx)

    if len(np.unique(y_tr_idx[keep_idx])) >= 2:
        lr = LogisticRegression(C=2.0, max_iter=300, random_state=seed)
        lr.fit(Z_ref[keep_idx], y_tr_idx[keep_idx])
        P_lr = np.zeros((n_te, len(classes)), dtype=np.float64)
        lr_p = lr.predict_proba(Z_qry)
        for j, ci in enumerate(lr.classes_):
            P_lr[:, int(ci)] = lr_p[:, j]
    else:
        P_lr = P_scanvi.copy()

    P_heads = 0.60 * P_scanvi + 0.25 * P_knn + 0.15 * P_lr
    P_heads /= np.maximum(P_heads.sum(axis=1, keepdims=True), 1e-12)
    return P_heads, Z_qry


def main():
    print("Reading input files...", flush=True)
    input_train = ad.read_h5ad(par["input_train"])
    input_test = ad.read_h5ad(par["input_test"])

    g_idx = _select_hvg_plus_rare_markers(input_train, max_extra=int(par["max_extra_markers"]))
    print(f"Selected {len(g_idx)} / {input_train.n_vars} genes (HVG + rare-class marker rescue).", flush=True)

    X_tr = input_train.layers["counts"][:, g_idx] if "counts" in input_train.layers else input_train.X[:, g_idx]
    X_te = input_test.layers["counts"][:, g_idx] if "counts" in input_test.layers else input_test.X[:, g_idx]
    b_tr = input_train.obs["batch"].astype(str).values
    y_tr = input_train.obs["label"].astype(str).values
    b_te = input_test.obs["batch"].astype(str).values
    classes = np.unique(y_tr)

    print("Training Branch A (dispersion='gene')...", flush=True)
    P_gene, Z_gene = _train_joint_branch(
        X_tr, X_te, b_tr, y_tr, b_te, classes,
        dispersion="gene",
        n_latent=int(par["n_latent"]),
        n_hidden=int(par["n_hidden"]),
        n_layers=int(par["n_layers"]),
        scvi_epochs=int(par["scvi_epochs"]),
        scanvi_epochs=int(par["scanvi_epochs"]),
        seed=int(par["seed"]),
    )

    print("Training Branch B (dispersion='gene-batch')...", flush=True)
    P_gb, Z_gb = _train_joint_branch(
        X_tr, X_te, b_tr, y_tr, b_te, classes,
        dispersion="gene-batch",
        n_latent=int(par["n_latent"]),
        n_hidden=int(par["n_hidden"]),
        n_layers=int(par["n_layers"]),
        scvi_epochs=int(par["scvi_epochs"]),
        scanvi_epochs=int(par["scanvi_epochs"]),
        seed=int(par["seed"]) + 1,
    )

    P_ens = 0.50 * P_gene + 0.50 * P_gb
    smooth_alpha = float(par["smooth_alpha"])
    if smooth_alpha > 0.0:
        Z_dual = normalize(np.hstack([Z_gene, Z_gb]), norm="l2", axis=1)
        W_q = _build_query_smooth_graph(Z_dual, b_te, k=12)
        P_final = (1.0 - smooth_alpha) * P_ens + smooth_alpha * (W_q @ P_ens)
    else:
        P_final = P_ens

    label_pred = classes[np.argmax(P_final, axis=1)]

    print("Writing prediction output...", flush=True)
    output = ad.AnnData(
        obs=pd.DataFrame({"label_pred": label_pred}, index=input_test.obs.index),
        uns={
            "method_id": meta["name"],
            "dataset_id": input_test.uns["dataset_id"],
            "normalization_id": input_test.uns["normalization_id"],
        },
    )
    output.write_h5ad(par["output"], compression="gzip")
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
