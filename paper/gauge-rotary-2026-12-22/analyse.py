"""Summaries of run_gauge.py. Reads only the files under raw/; loads no model. New code, 2026-12-22.
usage: python analyse.py   -> summary.json and the printed tables"""
import json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); out = {}
for m in ("pythia-70m", "pythia-160m"):
    d = f"{H}/raw/{m}"; g = pd.read_csv(f"{d}/gauges.csv"); r = {}
    ph = pd.read_parquet(f"{d}/per_head_factor.parquet"); z = np.load(f"{d}/spectra_and_states.npz"); tr = np.load(f"{d}/trained.npz")
    g["group"] = g.kind + np.where(g.kind.str.startswith("diag"), "_a" + g.amplitude.astype(str), "")
    g["valid"] = g.max_logit_diff <= 1e-8
    for k, x in g.groupby("group", sort=False):
        q = ph[ph.gauge.isin(x.gauge)]
        r[k] = dict(n=len(x), max_logit_diff=x.max_logit_diff.max(), min_logit_diff=x.max_logit_diff.min(), function_preserving=int(x.valid.sum()),
            S_change=[x.S_rel_change.min(), x.S_rel_change.median(), x.S_rel_change.max()],
            cos10=[x.cos10_min.min(), x.cos10_min.median(), x.cos10_min.max()], moved10=int((x.cos10_min < .9).sum()),
            bands10=x.bands10.value_counts().to_dict(),
            cos20=[x.cos20_min.min(), x.cos20_min.median(), x.cos20_min.max()], moved20=int((x.cos20_min < .9).sum()),
            costop=[x.costop_min.min(), x.costop_min.median(), x.costop_min.max()], movedtop=int((x.costop_min < .9).sum()),
            gram_change_median_by_factor={f: float(q[q.factor == f].gram_rel_change.median()) for f in "QKVO"}, gram_change_median=float(q.gram_rel_change.median()))
    # the four-plane comparison of the original run, with function-preserving gauges in place of the old ones
    def plane(key):
        v = z[f"{key}__vec20"][:, :10]; ra = z[f"{key}__ratio"][:10]; return v[:, sorted(np.argsort(-ra, kind="stable")[:2])]
    for nm, keys in (("valid", ["trained", "balanced", "diag_s101_a0.8", "diag_s202_a0.8"]), ("old", ["trained", "old_balanced", "old_diag_s101", "old_diag_s202"])):
        P = [plane(k) for k in keys]
        r[f"four_planes_{nm}"] = dict(min_pair_cos=float(min(np.linalg.svd(P[i].T @ P[j], compute_uv=False).min() for i in range(4) for j in range(i))),
            projector_sum=np.linalg.eigvalsh(sum(p @ p.T for p in P))[::-1][:8].round(4).tolist())
    f = pd.read_csv(f"{d}/fibre_arm.csv"); a = f[f.target.notna()]; T = []
    for t, x in a.groupby("target", sort=False):
        s = lambda k: x[x.kind == k].damage
        T.append(dict(target=t, displacement=float(x[x.kind == "flatten"].displacement.iloc[0]), flatten=float(s("flatten").iloc[0]), flip=float(s("flip").iloc[0]),
            rotation=float(s("rotation_matched").median()), rotation_all=s("rotation_matched").round(4).tolist(), signs=float(s("signs_matched").median()), signs_all=s("signs_matched").round(4).tolist(),
            signs_disp=x[x.kind == "signs_matched"].displacement.round(4).tolist(), **{f"rot{d_}": float(s(f"rotation_{d_}").mean()) for d_ in (.25, .5, 1., 1.5)}))
    T = pd.DataFrame(T); print(m); print(T.drop(columns=["rotation_all", "signs_disp"]).round(4).to_string())
    st = a[a.stored.notna()]
    r["fibre"] = dict(heads=T.to_dict("records"), median_abs={k: float(T[k].abs().median()) for k in ("flatten", "rotation", "signs", "flip")},
        heads_where_larger_than_flattening={k: int((T[k].abs() > T.flatten.abs()).sum()) for k in ("rotation", "signs", "flip")},
        max_writer_gram_change=float(a[a.kind != "flatten"].writer_gram_change.max()), max_reader_gram_change_signs=float(a[a.kind.isin(["signs_matched", "flip"])].reader_gram_change.max()),
        rotation_reader_gram_change=[float(a[a.kind == "rotation_matched"].reader_gram_change.min()), float(a[a.kind == "rotation_matched"].reader_gram_change.max())],
        sweep_median_abs={k: float(T[k].abs().median()) for k in ("rot0.25", "rot0.5", "rot1.0", "rot1.5")}, stored_vs_now_max_abs=float((st.damage - st.stored).abs().max()))
    rp = json.load(open(f"{d}/reproduction.json")); r["reproduction"] = {k: rp[k] for k in ("pooled_state_rel_diff", "eigenvalue_max_rel_diff_top20", "posratio_max_rel_diff", "clean_induction_gain", "clean_induction_gain_stored", "trained_bands10", "trained_bands20")}
    for k, v in r.items():
        if k != "fibre": print(k, json.dumps(v, default=float))
    print({k: v for k, v in r["fibre"].items() if k != "heads"}); out[m] = r
json.dump(out, open(f"{H}/summary.json", "w"), indent=1, default=float)
