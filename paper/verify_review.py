#!/usr/bin/env python3
"""The checks made after a review of the paper, reproducible from the tables of this repository.

    python3 verify_review.py --repo ..
"""
import argparse, os, numpy as np, pandas as pd

def sqrtm(A):
    w, V = np.linalg.eigh(A); return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
def isqrtm(A):
    w, V = np.linalg.eigh(A); return V @ np.diag(w ** -0.5) @ V.T

def math_checks():
    print("== 1.2 triple is not injective on the ordered cone pair ==")
    rng = np.random.default_rng(0); d = 5
    X = rng.normal(size=(d, d)); q = X @ X.T + 0.5 * np.eye(d)
    Y = rng.normal(size=(d, d)); K = Y @ Y.T + 0.5 * np.eye(d)
    def triple(q, K):
        S = sqrtm(q) @ K @ sqrtm(q)
        return S / np.trace(S), np.log(np.trace(S)), isqrtm(S) @ sqrtm(q) @ sqrtm(K)
    A = triple(q, K)
    for mu in (2.7, 0.31):
        B = triple(mu * q, K / mu)
        print(f"   mu={mu}: dS={np.abs(A[0]-B[0]).max():.1e} dlogtr={abs(A[1]-B[1]):.1e} dQ={np.abs(A[2]-B[2]).max():.1e}")
    a, b = 0.3, 0.55
    q2, K2 = np.diag([a, 1-a]), np.diag([b, 1-b])
    print("   commuting trace-one swap gives equal S:",
          np.allclose(sqrtm(q2) @ K2 @ sqrtm(q2), sqrtm(K2) @ q2 @ sqrtm(K2)))
    print("== 1.3 Q = I, never -I, when the Grams commute ==")
    V = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    qc = V @ np.diag([3., 2., 1., .5]) @ V.T; Kc = V @ np.diag([1., 4., 2., .7]) @ V.T
    S = sqrtm(qc) @ Kc @ sqrtm(qc); Q = isqrtm(S) @ sqrtm(qc) @ sqrtm(Kc)
    print("   Q == I:", np.allclose(Q, np.eye(4)), "  Q == -I:", np.allclose(Q, -np.eye(4)))
    print("== 1.4 Peirce-compression counterexample under degeneracy ==")
    H = np.diag([1., 0., 0.]); Ep = np.eye(3) - np.diag([0., 0., 1.])
    print("   E' commutes with H:", np.allclose(Ep @ H, H @ Ep),
          "  compressed == original:", np.allclose(Ep @ H @ Ep, H))
    print("== 2.2 / 4.2 the RW-PCA gauges preserve the function, not the pooled matrix ==")
    Q0 = rng.normal(size=(12, 4)); K0 = rng.normal(size=(12, 4))
    D = np.exp(rng.uniform(-0.8, 0.8, 4))
    print("   |QK^T - (QD)(K/D)^T| =", np.abs(Q0 @ K0.T - (Q0 * D) @ (K0 / D).T).max())
    G0 = Q0 @ Q0.T; G1 = (Q0 * D) @ (Q0 * D).T
    n0, n1 = G0 / np.trace(G0), G1 / np.trace(G1)
    print("   normalized factor Gram relative change:", round(float(np.linalg.norm(n0-n1)/np.linalg.norm(n0)), 3))

def data_checks(R):
    iv = pd.read_parquet(os.path.join(R, "interventions.parquet"))
    ht = pd.read_parquet(os.path.join(R, "hessian_typing.parquet"))
    tri = pd.read_parquet(os.path.join(R, "triangles.parquet"))
    rw = pd.read_parquet(os.path.join(R, "rw_pca.parquet"))
    print("\n== 3.1 unique units vs ridge-expanded rows ==")
    for k, g in ht.groupby("intervention"):
        print(f"   {k:20s} rows={len(g):4d} units={g.groupby(['model','target']).ngroups:4d}")
    print("== 1.4 (data) no plane deletion realizes the failure mode ==")
    pdl = ht[ht.intervention == "plane_deletion"]
    print("   frame energy min/median/max:", round(pdl.gibbs_frame_energy.min(), 4),
          round(pdl.gibbs_frame_energy.median(), 4), round(pdl.gibbs_frame_energy.max(), 3))
    print("== 5.2 the abstract's maximum ==")
    sf = iv[iv.intervention == "sign_flip"]
    top = sf.nlargest(3, "fraction_gain_destroyed")[["model", "target", "fraction_gain_destroyed"]]
    print(top.to_string(index=False))
    print("== 5.1 operator distances ==")
    print("   sign flip:", sorted(sf.operator_orientation_change.unique()),
          "  flattening:", np.round(iv[iv.intervention=="spectrum_flattening"]
                                    .operator_change.describe()[["min","50%","max"]].values, 3))
    print("== 3.2 twelve-draw separations ==")
    summ = tri[(tri.row_kind == "triangle_surrogate_summary") &
               (tri.statistic == "compact_holonomy_per_support_dim")]
    sur = tri[tri.row_kind == "v_triangle_surrogate"]
    for r in summ.itertuples():
        s = sur[sur.model == r.model].groupby("surrogate_draw").compact_holonomy_per_support_dim.median()
        if len(s):
            print(f"   {r.model}: real {r.real_median:.5f}  draw-median range [{s.min():.5f},{s.max():.5f}]"
                  f"  scale {r.surrogate_robust_scale:.2e}  reported sigma {r.separation:.1f}"
                  f"  below-real {int(r.surrogate_draw_medians_below_real)}/{int(r.surrogate_draws)}")
    print("== 3.3 branch-cut fractions, real vs surrogate ==")
    real = tri[(tri.row_kind == "v_triangle") & (tri.ridge_value == 1e-9) & (tri.polar_method == "ridge")]
    for m in real.model.unique():
        print(f"   {m}: real {real[real.model==m].near_minus_one_branch_cut.mean():.3f}"
              f"  surrogate {sur[sur.model==m].near_minus_one_branch_cut.mean():.3f}")
    print("== 4.1 the deleted PosRatio plane is not Wang's top-ten selection ==")
    ed = rw[rw.row_kind == "eigendirection"]
    gp = rw[(rw.row_kind == "gauge_plane") & (rw.gauge == "trained")]
    for m, g in ed.groupby("model"):
        top10 = sorted(g[g.band < 10].nlargest(2, "position_ratio").band.astype(int).tolist())
        top20 = sorted(g.nlargest(2, "position_ratio").band.astype(int).tolist())
        print(f"   {m}: Wang top-10 rule {top10}   run's top-20 rule (deleted) {top20}"
              f"   gauge-arm trained plane {gp[gp.model==m].selected_bands.iloc[0]}")
    print("== 4.3 task specificity of the plane deletions ==")
    pl = iv[iv.intervention == "plane_deletion"].copy()
    pl["nll_multiple"] = pl.intervened_natural_loss / pl.clean_natural_loss
    pl["gain_per_nat"] = pl.fraction_gain_destroyed / pl.delta_natural_loss
    print(pl[["model", "target", "fraction_gain_destroyed", "delta_natural_loss",
              "nll_multiple", "gain_per_nat"]].round(3).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True)
    a = ap.parse_args(); math_checks(); data_checks(a.repo)
