#!/usr/bin/env python3
"""Emit every manuscript constant from the published tables, and resolve each
report-to-table discrepancy by naming the aggregation that produces each number.

    python3 reconcile.py --repo /path/to/communication-transport --out constants.json

Writes a machine-readable JSON and prints a human-readable ledger.  The paper's
numbers are taken from this script's output, not from report2.md; where report2.md
differs, the DISCREPANCIES section below names the aggregation on both sides.
"""
from __future__ import annotations

import argparse
import json
import os
from fractions import Fraction

import numpy as np
import pandas as pd

MODELS = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "gpt2"]
SHORT = {"EleutherAI/pythia-70m": "70m", "EleutherAI/pythia-160m": "160m", "gpt2": "gpt2"}


def load(repo, name):
    return pd.read_parquet(os.path.join(repo, name + ".parquet"))


def has_compact_angle(phi):
    """Rows of thomas_wigner.parquet whose recorded phi_model is a compact angle.

    A 2x2 operator has a compact angle only if its determinant is positive: then its
    orthogonal polar factor Z is a rotation.  For a negative determinant Z is a
    reflection.  The run recorded phi_model = atan2(Z21 - Z12, Z11 + Z22) in every
    row and did not store the determinant.  For a reflection both arguments are zero
    up to round-off, small integer multiples of one power of two, so phi_model and
    the envelope_occupancy computed from it mean nothing.

    The test: the tangent or the cotangent of such a phi_model is a fraction with
    small integers.  In the published table 243 of the 564 rows agree with a fraction
    with integers below 300 to 4e-16, and no other row comes closer than 3e-8, so the
    tolerance 1e-12 separates them.
    """
    y, x = np.abs(np.sin(phi)), np.abs(np.cos(phi))
    ratio = np.minimum(x, y) / np.maximum(x, y)
    nearest = [float(Fraction(float(r)).limit_denominator(299)) for r in ratio]
    return np.abs(ratio - nearest) > 1.0e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default="constants.json")
    a = ap.parse_args()
    R = a.repo
    C: dict[str, object] = {}
    D: list[dict[str, str]] = []

    iv = load(R, "interventions")
    ht = load(R, "hessian_typing")
    tw = load(R, "thomas_wigner")
    tri = load(R, "triangles")
    lie = load(R, "lie_identification")
    dc = load(R, "dense_crosschecks")
    mf = load(R, "map_families")
    cm = load(R, "communities")
    oc = load(R, "operator_core_records")
    sp = load(R, "layer_span_profiles")
    lt = load(R, "layer_transport_fits")
    rw = load(R, "rw_pca")
    rp = load(R, "rope_transport")
    ts = load(R, "ternary_synergy")
    eb = pd.read_parquet(os.path.join(R, "exceptional_branch", "comparison.parquet"))

    # ---- scalar map -------------------------------------------------------
    C["dense_crosscheck_max_residual"] = float(dc.absolute_residual.max())
    C["dense_crosscheck_max_residual_by_model"] = {
        SHORT[m]: float(g.absolute_residual.max()) for m, g in dc.groupby("model")}
    hh = mf[mf.edge_class.str.startswith("head_head")]
    C["channel_census"] = {
        SHORT[m]: {r.edge_class[-1]: {"above": float(r.above_z2_fraction),
                                      "below": float(r.below_z_minus2_fraction),
                                      "selected": int(r.n_selected)}
                   for r in g.itertuples()}
        for m, g in hh.groupby("model")}
    C["core_C_residual_max"] = float(oc.core_C_residual.abs().max())
    C["communities"] = {
        SHORT[m]: {"modularity": float(g.modularity.iloc[0]),
                   "labelled_communities": int((g.community >= 0).pipe(lambda s: g.loc[s, "community"].nunique())),
                   "unassigned_heads": int((g.community < 0).sum()),
                   "induction_community_size": int(g.is_induction_community.sum())}
        for m, g in cm.groupby("model")}
    D.append({"item": "number of communities",
              "report2": "five communities per model",
              "table": "five labelled communities (0-4) per model plus an unassigned group "
                       "(community = -1) holding 16 / 20 / 11 heads",
              "resolution": "print 'five labelled communities and an unassigned remainder'"})

    # ---- interventions ----------------------------------------------------
    sf = iv[iv.intervention == "sign_flip"]
    fl = iv[iv.intervention == "spectrum_flattening"]
    C["sign_flip"] = {
        "rows_in_interventions_table": int(len(sf)),
        "unique_targets": int(sf.groupby(["model", "target"]).ngroups),
        "max_abs_scalar_coupling_change": float(sf.scalar_coupling_change.abs().max()),
        "max_ratio": float(sf.ratio_to_mean_ablation_damage.max()),
        "argmax_ratio": sf.loc[sf.ratio_to_mean_ablation_damage.idxmax(), ["model", "target"]].tolist(),
        "L4H11_gpt2": {
            "deletion": float(sf[(sf.model == "gpt2") & (sf.target == "L4H11")].deletion_fraction_gain_destroyed.iloc[0]),
            "flip": float(sf[(sf.model == "gpt2") & (sf.target == "L4H11")].fraction_gain_destroyed.iloc[0])},
    }
    C["flattening"] = {
        "median_coupling_change_by_model": {SHORT[m]: float(g.scalar_coupling_change.median())
                                            for m, g in fl.groupby("model")},
        "median_gain_destroyed_by_model": {SHORT[m]: float(g.fraction_gain_destroyed.median())
                                           for m, g in fl.groupby("model")},
        "max_abs_coupling_change": float(fl.scalar_coupling_change.abs().max()),
    }
    ab = iv[(iv.intervention == "mean_ablation") & (iv.target == "induction_community")]
    C["community_ablation"] = {SHORT[r.model]: {"gain": float(r.fraction_gain_destroyed),
                                                "dnll": float(r.delta_natural_loss)}
                               for r in ab.itertuples()}

    # ---- Hessian typing ---------------------------------------------------
    per = {}
    for kind, g in ht.groupby("intervention"):
        per[kind] = {
            "rows_ridge_expanded": int(len(g)),
            "unique_model_target_pairs": int(g.groupby(["model", "target"]).ngroups),
            "ridges": sorted(set(float(x) for x in g.ridge.unique())),
            "spectral_median": float(g.gibbs_spectral_energy.median()),
            "spectral_min": float(g.gibbs_spectral_energy.min()),
            "spectral_max": float(g.gibbs_spectral_energy.max()),
            "frame_median": float(g.gibbs_frame_energy.median()),
            "frame_max": float(g.gibbs_frame_energy.max()),
        }
    per["spectrum_flattening"]["spectral_median_by_model"] = {
        SHORT[m]: float(g.gibbs_spectral_energy.median())
        for m, g in ht[ht.intervention == "spectrum_flattening"].groupby("model")}
    C["hessian_typing"] = per
    D.append({"item": "sign-flip row count",
              "report2": "all 87 rows",
              "table": f"{per['sign_flip']['rows_ridge_expanded']} ridge-expanded rows "
                       f"= {per['sign_flip']['unique_model_target_pairs']} unique (model, target) pairs "
                       f"x {len(per['sign_flip']['ridges'])} ridges; every one exactly 0",
              "resolution": "print '90 ridge-expanded rows (30 unique targets x 3 ridges)'; "
                            "no grouping of this table yields 87"})
    D.append({"item": "flattening spectral energy range",
              "report2": "spectral energy 0.20-0.77",
              "table": "per-model medians "
                       + ", ".join(f"{k} {v:.3f}" for k, v in per["spectrum_flattening"]["spectral_median_by_model"].items())
                       + f"; pooled range {per['spectrum_flattening']['spectral_min']:.3f}-"
                         f"{per['spectrum_flattening']['spectral_max']:.3f}",
              "resolution": "print the per-model medians 0.203-0.703 and the pooled range separately; "
                            "0.77 matches no aggregation of this table"})
    D.append({"item": "flattening frame component bound",
              "report2": "frame component <= 1.2e-29",
              "table": f"median {per['spectrum_flattening']['frame_median']:.2e}, "
                       f"maximum {per['spectrum_flattening']['frame_max']:.2e}",
              "resolution": "1.2e-29 is the median, not a bound; assert the maximum 3.6e-29"})

    # ---- Thomas-Wigner ----------------------------------------------------
    # The medians of |phi_model| and of the occupancy are over the rows that have a
    # compact angle.  The other columns do not depend on phi_model and use all rows.
    twrows = {}
    for (arm, m), g in tw.groupby(["arm", "model"]):
        ang = g[has_compact_angle(g.phi_model)]
        twrows[f"{arm}|{SHORT[m]}"] = {
            "rows": int(len(g)),
            "rows_with_compact_angle": int(len(ang)),
            "intersection_median": float(g.intersection_support_dimension.median()),
            "union_median": float(g.union_support_dimension.median()),
            "pair_residual_max": float(g.pair_formula_residual.max()),
            "oddness_residual_max": float(g.forward_reverse_oddness_residual.max()),
            "abs_phi_model_median": float(np.median(np.abs(ang.phi_model))),
            "occupancy_median": float(ang.envelope_occupancy.median()),
            "dominant_plane_median": float(g.dominant_plane_compact_energy_fraction.median()),
        }
    C["thomas_wigner"] = twrows
    agg = tw[tw.arm.str.startswith("aggregate")]
    C["thomas_wigner_aggregate_residual_max"] = {
        "pair": float(agg.pair_formula_residual.max()),
        "oddness": float(agg.forward_reverse_oddness_residual.max())}
    D.append({"item": "aggregate-arm residual bound",
              "report2": "pair residual and forward/reverse oddness both 0 to 5e-16",
              "table": f"pair {float(agg.pair_formula_residual.max()):.2e}, "
                       f"oddness {float(agg.forward_reverse_oddness_residual.max()):.2e} "
                       "(the oddness maximum is on the 160m layer-pool arm)",
              "resolution": "assert 6.0e-16 for the aggregate arm"})
    cp = tw[tw.arm == "aggregate_community_pool"]
    C["community_pool"] = {SHORT[r.model]: {
        "union": int(r.union_support_dimension), "intersection": int(r.intersection_support_dimension),
        "t": float(r.t), "s": float(r.s), "alpha": float(r.alpha),
        "phi_predicted": float(r.phi_predicted), "phi_pair": float(r.phi_pair),
        "pair_residual": float(r.pair_formula_residual), "phi_model": float(r.phi_model),
        "model_residual": float(r.model_prediction_residual), "envelope": float(r.envelope),
        "occupancy": float(r.envelope_occupancy), "edges": int(r.model_operator_edges),
        "support_regime": ("R3: no common support, ridge continuation" if r.intersection_support_dimension == 0
                           else "R1: exact common support" if r.intersection_support_dimension == r.union_support_dimension
                           else "R2: partial common support")}
        for r in cp.itertuples()}

    # ---- triangles --------------------------------------------------------
    summ = tri[tri.row_kind == "triangle_surrogate_summary"]
    C["triangle_separations"] = {
        SHORT[m]: {r.statistic: {"real_median": float(r.real_median), "real_n": int(r.real_n),
                                 "surrogate_median": float(r.surrogate_median_of_draw_medians),
                                 "robust_scale": float(r.surrogate_robust_scale),
                                 "separation": float(r.separation),
                                 "draws_below": int(r.surrogate_draw_medians_below_real),
                                 "draws": int(r.surrogate_draws)}
                   for r in g.itertuples()}
        for m, g in summ.groupby("model")}
    real = tri[(tri.row_kind == "v_triangle") & (tri.ridge_value == 1.0e-9) & (tri.polar_method == "ridge")]
    C["triangle_census"] = {SHORT[m]: {"triples": int(g.triple_id.nunique()),
                                       "rows": int(len(g)),
                                       "branch_cut_fraction": float(g.near_minus_one_branch_cut.mean()),
                                       "support_dimension": float(g.support_dimension.iloc[0])}
                            for m, g in real.groupby("model")}

    # ---- algebra identification -------------------------------------------
    base = lie[(lie.row_kind == "random_plane_baseline")
               & (~lie.saturated_full_so.fillna(False).astype(bool))]
    C["excess_closure"] = {
        "global_max": float(base.excess_closure.max()),
        "argmax": base.loc[base.excess_closure.idxmax(), ["model", "ambient_dimension", "generator_dimension"]].tolist(),
        "by_model_max": {SHORT[m]: {"value": float(g.excess_closure.max()),
                                    "m": int(g.loc[g.excess_closure.idxmax(), "ambient_dimension"]),
                                    "k": int(g.loc[g.excess_closure.idxmax(), "generator_dimension"])}
                         for m, g in base.groupby("model")},
        "m26_max_by_model": {SHORT[m]: float(g[g.ambient_dimension == 26].excess_closure.max())
                             for m, g in base.groupby("model")},
    }
    cf = lie[(lie.row_kind == "candidate_fit") & (lie.ambient_dimension == 26)]
    C["candidate_fit_m26"] = {SHORT[m]: {"best_distance": float(g.candidate_chordal_distance.min()),
                                         "best_candidate": g.loc[g.candidate_chordal_distance.idxmin(), "candidate"]}
                              for m, g in cf.groupby("model")}
    ec = lie[lie.row_kind == "exact_control"].drop_duplicates("control")
    C["exact_controls"] = {str(r.control): float(r.closure_defect) for r in ec.itertuples()}
    ss = lie[lie.row_kind == "surrogate_summary"]
    C["surrogate_separation_at_max_excess"] = {}
    for m, info in C["excess_closure"]["by_model_max"].items():
        full = [k for k in MODELS if SHORT[k] == m][0]
        sub = ss[(ss.model == full) & (ss.ambient_dimension == info["m"])
                 & (ss.generator_dimension == info["k"])]
        C["surrogate_separation_at_max_excess"][m] = {
            str(r.surrogate_kind): float(r.surrogate_separation) for r in sub.itertuples()}

    # ---- transport / span collapse ----------------------------------------
    hhsp = sp[sp.edge_class.str.startswith("head_head")]
    C["collapse"] = {}
    for (m, ec_), g in hhsp.groupby(["model", "edge_class"]):
        fitted = g[g.transport_control == "fitted"].collapse_fraction.median()
        perm = g[g.transport_control.str.startswith("token_permuted")].groupby("transport_control").collapse_fraction.median()
        C["collapse"].setdefault(SHORT[m], {})[ec_[-1]] = {
            "fitted": float(fitted), "permuted": [float(x) for x in perm.values]}
    cc = lt[lt.transport_kind == "compact_angle_calibration"]
    C["compact_angle"] = {SHORT[m]: {"real_median": float(g.real_compact_angle_norm.median()),
                                     "bootstrap_median": float(g.bootstrap_change_median.median()),
                                     "permuted_median": float(g.token_permuted_compact_norm_median.median()),
                                     "fraction_exceeding_floor": float(g.exceeds_bootstrap_floor.mean())}
                          for m, g in cc.groupby("model")}
    od = lt[lt.transport_kind == "outlier_deleted_fit"]
    # The outlier-deleted fit was run at one transport ridge only, so the raw fits
    # are compared at that ridge; the pooled median over all ridges is kept apart.
    basefit = lt[lt.transport_kind.isna() & (lt.model == "gpt2") & (lt.anchor_layer == 6)]
    od_ridges = sorted(set(float(x) for x in od[od.model == "gpt2"].ridge_multiplier))
    assert len(od_ridges) == 1, od_ridges
    C["gpt2_outlier_arm"] = {
        "coordinates": str(od[od.model == "gpt2"].outlier_coordinates.iloc[0]),
        "ridge_multiplier": od_ridges[0],
        "r2_polar_with": float(basefit[basefit.ridge_multiplier == od_ridges[0]].heldout_r2_polar.median()),
        "r2_polar_with_all_ridges_pooled": float(basefit.heldout_r2_polar.median()),
        "r2_polar_without": float(od[od.model == "gpt2"].heldout_r2_polar.median())}

    # ---- RW-PCA / RoPE ----------------------------------------------------
    ed = rw[rw.row_kind == "eigendirection"]
    sel = ed[ed.selected_posratio.astype(str) == "True"]
    C["posratio_bands"] = {SHORT[m]: {"bands": [int(b) for b in g.band],
                                      "log_gaps": [float(x) for x in g.nearest_log_gap],
                                      "position_ratio": [float(x) for x in g.position_ratio]}
                           for m, g in sel.groupby("model")}
    gaps = [float(x) for g in C["posratio_bands"].values() for x in g["log_gaps"]]
    D.append({"item": "PosRatio band log-gaps",
              "report2": "nearest log-gaps 0.017-0.061",
              "table": "selected-band gaps " + ", ".join(f"{x:.3f}" for x in sorted(gaps))
                       + " (gpt2 band 0 at 0.247 lies outside the quoted range)",
              "resolution": "quote 0.020-0.046 for the five Pythia/gpt2 bands and gpt2 band 0 separately"})
    C["rope"] = {
        "exact_loop_residual_max": float(rp.exact_loop_residual.max()),
        "visible_rank_50": {SHORT[m]: int(g.visible_rank_at_0_5_energy.dropna().iloc[0])
                            for m, g in rp[rp.visible_rank_at_0_5_energy.notna()].groupby("model")},
        "visible_rank_90": {SHORT[m]: int(g.visible_rank_at_0_9_energy.dropna().iloc[0])
                            for m, g in rp[rp.visible_rank_at_0_9_energy.notna()].groupby("model")},
    }

    # ---- ternary ----------------------------------------------------------
    tr = ts[ts.record_type == "triple"]
    worst = tr.loc[tr.induction_synergy.idxmin()]
    C["ternary"] = {
        "most_redundant_triple": {"model": SHORT[worst.model],
                                  "triple": [str(worst.k), str(worst.j), str(worst.i)],
                                  "synergy": float(worst.induction_synergy),
                                  "prompt_sd": float(worst.induction_prompt_synergy_std),
                                  "triple_effect": float(worst.triple_ablation_induction_effect)},
        "gpt2_max_abs_synergy": float(tr[tr.model == "gpt2"].induction_synergy.abs().max()),
        "positive_control": {r.feature_set: float(r.held_out_r2)
                             for r in ts[ts.record_type == "positive_control"].drop_duplicates("feature_set").itertuples()},
    }
    pr = ts[(ts.record_type == "prediction") & (ts.estimator == "ridge")
            & (ts.target == "induction_synergy")]
    C["ternary"]["ridge_r2"] = {
        f"{SHORT[r.model]}|{r.split}|{r.feature_set}": float(r.held_out_r2)
        for r in pr.itertuples() if not pd.isna(r.held_out_r2)}

    # ---- exceptional branch ----------------------------------------------
    mp = eb[(eb.record_type == "mass_partition") & (eb.component == "52")]
    rot = eb[eb.record_type == "rotation_family"]
    ph = eb[eb.record_type == "projector_health"]
    C["exceptional"] = {
        "wedge_52_fraction_mean": float(mp.mean_fraction.iloc[0]),
        "wedge_52_fraction_sd": float(mp.std_fraction.iloc[0]),
        "trace_formula_max_residual": float(mp.trace_formula_max_residual.iloc[0]),
        "projector_residual_max": float(max(ph.projector_residual.iloc[0], ph.orthogonality_residual.iloc[0],
                                            ph.complement_projector_residual.iloc[0])),
        "f4_infinitesimal_cubic_defect": float(rot[rot.rotation_family == "F4_preserving_52"].infinitesimal_cubic_defect.iloc[0]),
        "f4_finite_cubic_change": float(rot[rot.rotation_family == "F4_preserving_52"].finite_cubic_change.iloc[0]),
        "deform_273_finite_cubic_change": float(rot[rot.rotation_family == "structure_deforming_273"].finite_cubic_change.iloc[0]),
        "full_o26_finite_cubic_change": float(rot[rot.rotation_family == "full_O26"].finite_cubic_change.iloc[0]),
    }
    D.append({"item": "exceptional-branch wedge 52-fraction",
              "report2": "0.169 +- 0.030",
              "table": f"{C['exceptional']['wedge_52_fraction_mean']:.4f} +- "
                       f"{C['exceptional']['wedge_52_fraction_sd']:.4f} "
                       "(mass_partition row of exceptional_branch/comparison.parquet; "
                       "observations.json rounds it to 0.159)",
              "resolution": "print the table value 0.159 +- 0.033"})
    D.append({"item": "F4-preserving cubic change",
              "report2": "3.7e-16",
              "table": f"infinitesimal defect {C['exceptional']['f4_infinitesimal_cubic_defect']:.2e}, "
                       f"finite change {C['exceptional']['f4_finite_cubic_change']:.2e} at amplitude 0.1",
              "resolution": "name which of the two is being quoted; the paper quotes the finite change 3.2e-16"})

    # ---- LFS boundary -----------------------------------------------------
    C["verification_boundary"] = {
        "tables_read": True,
        "npz_arrays_read": all(os.path.getsize(os.path.join(R, n)) > 1024
                               for n in ("layer_transports.npz", "rw_pca_projectors.npz")
                               if os.path.exists(os.path.join(R, n))),
        "note": "Every constant here is a summary of the published Parquet tables. The NPZ "
                "arrays are Git-LFS objects; when they are pointer stubs the operator-level "
                "quantities behind the tables have not been independently recomputed."}

    C["discrepancies"] = D
    with open(a.out, "w") as f:
        json.dump(C, f, indent=1, default=str)

    print("=" * 78)
    print("DISCREPANCIES report2.md vs tables")
    print("=" * 78)
    for d in D:
        print(f"\n* {d['item']}\n  report2: {d['report2']}\n  table:   {d['table']}\n  fix:     {d['resolution']}")
    print("\n" + "=" * 78)
    print("KEY CONSTANTS")
    print("=" * 78)
    for k in ("dense_crosscheck_max_residual", "core_C_residual_max", "sign_flip",
              "flattening", "community_ablation", "excess_closure", "candidate_fit_m26",
              "community_pool", "compact_angle", "gpt2_outlier_arm", "ternary",
              "exceptional", "verification_boundary"):
        print(f"\n{k}: {json.dumps(C[k], indent=1, default=str)}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
