"""A pooled matrix built from the composites, which every function-preserving factor gauge fixes. New code, 2026-12-22.
Added AFTER the results of run_gauge.py were known; it is not part of PLAN.md.
S_comp = interface + sum over heads of the unit-trace versions of
  OV:  M M^T and M^T M,  M = W_O W_V^T
  QK:  the averages of N N^T and N^T N over the torus of relative rotations R, N(R) = W_Q R W_K^T.
       Over the torus a 2x2 plane block G averages to tr(G)/2 I and blocks between planes average to 0, so
       avg N N^T = sum_j |K_j|^2/2 Q_j Q_j^T + Q_p K_p^T K_p Q_p^T  (j: rotary planes, p: the 48 pass-through).
A gauge that keeps every N(R) and W_O W_V^T keeps S_comp. The old rewritings change N(R) and are the negative control.
usage: python composite_state.py MODEL_SHORT OUTDIR   (needs OUTDIR/trained.npz, gauge_matrices.npz)"""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get("ALBERT_ENGINE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))))
import numpy as np, torch; torch.set_num_threads(4)
from communication_transport.config import RunConfig
from communication_transport import model_io, weights as wmod
short, out = sys.argv[1:3]
model = model_io.load_model(f"EleutherAI/{short}", RunConfig(device="cpu")); W = wmod.extract_weights(short, model)
tr = np.load(f"{out}/trained.npz"); gm = np.load(f"{out}/gauge_matrices.npz"); iface = torch.from_numpy(tr["interface"])
pos = np.load(f"{out}/positional_activations.npz")["resid"].mean(0).astype(float); pos -= pos.mean(0, keepdims=True); tok = W.W_E.numpy()
PL = [[j, j + 8] for j in range(8)]; PA = list(range(16, 64))
def avg(q, k):
    s = q[:, PA] @ (k[:, PA].T @ k[:, PA]) @ q[:, PA].T
    for i in PL: s = s + .5 * (k[:, i] ** 2).sum() * q[:, i] @ q[:, i].T
    return s
def state(Q, K, V, O):
    S = iface.clone()
    for l in range(W.n_layers):
        for h in range(W.n_heads):
            q, k, v, o = Q[l, h], K[l, h], V[l, h], O[l, h]
            a = o @ (v.T @ v) @ o.T; b = v @ (o.T @ o) @ v.T; S += a / torch.trace(a) + b / torch.trace(b)
            c = avg(q, k); d = avg(k, q)
            S += c / torch.trace(c) + d / torch.trace(d)
    return .5 * (S + S.T)
def plane(S):
    ev, v = torch.linalg.eigh(S); v = v.flip(1).numpy()[:, :10]
    r = (np.linalg.norm(pos @ v, axis=0) ** 2 / np.linalg.norm(pos) ** 2) / np.maximum(np.linalg.norm(tok @ v, axis=0) ** 2 / np.linalg.norm(tok) ** 2, 1e-12 / W.d_model)
    b = sorted(np.argsort(-r, kind="stable")[:2].tolist()); return b, v[:, b], ev.flip(0).numpy(), r
S0 = state(W.Q, W.K, W.V, W.O); b0, P0, ev0, r0 = plane(S0); res = []
full = lambda X: torch.from_numpy(X if X.ndim == 4 else X[..., None] * np.eye(64))
for key in ["orthogonal_s1", "balanced_ov", "balanced", "old_diag_s101", "old_balanced"] + [f"diag_s{s}_a0.8" for s in [101, 202] + list(range(1, 19))]:
    A, B = full(gm[key + "__A"]), full(gm[key + "__B"]); it = lambda X: torch.linalg.inv(X).transpose(-1, -2)
    S = state(W.Q @ A, W.K @ it(A), W.V @ B, W.O @ it(B)); b, P, _, _ = plane(S)
    res.append(dict(gauge=key, change=float(torch.linalg.matrix_norm(S - S0) / torch.linalg.matrix_norm(S0)), bands=b, min_cos=float(np.linalg.svd(P0.T @ P, compute_uv=False).min()))); print(res[-1], flush=True)
T = tr["plane10"]; c = np.linalg.svd(T.T @ P0, compute_uv=False)
print("bands", b0, "cosines to the factor-Gram trained plane", c, "rel. distance of the two matrices", float(np.linalg.norm(S0.numpy() - tr["S"]) / np.linalg.norm(tr["S"])))
np.savez_compressed(f"{out}/composite_state.npz", S=S0.numpy(), ev=ev0, plane=P0, ratio=r0); json.dump(dict(bands=b0, cos_to_factor_plane=c.tolist(), eigenvalues_top12=ev0[:12].tolist(), posratio_top10=r0.tolist(), gauges=res), open(f"{out}/composite_state.json", "w"), indent=1)
