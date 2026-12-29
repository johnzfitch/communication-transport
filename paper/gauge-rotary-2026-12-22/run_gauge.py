"""Function-preserving gauge rerun and fixed-Gram arm. New code, 2026-12-22. See PLAN.md.
usage: python run_gauge.py MODEL_SHORT OUTDIR [--stage repro|gauge|fibre|all] [--smoke]"""
import os, sys, json, time, platform, hashlib
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[k] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.dont_write_bytecode = True
ENGINE = os.environ.get("ALBERT_ENGINE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # the folder that holds communication_transport/
sys.path.insert(0, ENGINE)
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
from communication_transport.config import RunConfig
from communication_transport import model_io, weights as wmod, rw_pca
from communication_transport.interventions import flatten_ov_factors

short = sys.argv[1]; out = sys.argv[2]; SMOKE = "--smoke" in sys.argv
stage = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "all"
name = f"EleutherAI/{short}"; os.makedirs(out, exist_ok=True)
STORE = f"{ENGINE}/outputs/full_run2" if os.path.isdir(f"{ENGINE}/outputs/full_run2") else ENGINE
T0 = time.time()
def say(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
cfg = RunConfig(device="cpu")
model = model_io.load_model(name, cfg); model.set_use_attn_result(False)
assert not torch.cuda.is_available()
W = wmod.extract_weights(name, model)
L, H, D, DH = W.n_layers, W.n_heads, W.d_model, W.d_head
RD = W.rotary_dim; HALF = RD // 2
assert RD == 16 and not W.rotary_adjacent_pairs
say(name, "loaded", (L, H, D, DH), "rotary_dim", RD)

# corpora: the same generator and draw order as build_corpora; natural text is drawn after these and is not needed
rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
vocab = model_io._valid_vocab(model); bos = model_io._bos(model); n = cfg.n_sequences
blk = vocab[torch.randint(len(vocab), (n, cfg.induction_block), generator=rng)]
induction = torch.cat([torch.full((n, 1), bos), blk, blk], 1)
position = torch.cat([torch.full((n, 1), bos), vocab[torch.randint(len(vocab), (n, cfg.position_length - 1), generator=rng)]], 1)
np.savez_compressed(f"{out}/tokens.npz", induction=induction.numpy(), position=position.numpy())
mid = L // 2; nm = f"blocks.{mid}.hook_resid_pre"
posraw = model_io.cache_activations(model, position, [nm], cfg)[nm]
np.savez_compressed(f"{out}/positional_activations.npz", resid=posraw.numpy())
positional = posraw.mean(0).double().numpy(); positional -= positional.mean(0, keepdims=True)
token = W.W_E.numpy()
PE = np.linalg.norm(positional) ** 2; TE = np.linalg.norm(token) ** 2
iface = torch.zeros(D, D, dtype=torch.float64)
rw_pca._add_normalized_state(iface, W.W_E.T); rw_pca._add_normalized_state(iface, W.W_U)

def analyse(S, base=None):
    ev, vec = torch.linalg.eigh(S); ev = ev.flip(0).numpy(); vec = vec.flip(1).numpy()
    p = np.array([np.linalg.norm(positional @ vec[:, i]) ** 2 / PE * D for i in range(20)])
    t = np.array([np.linalg.norm(token @ vec[:, i]) ** 2 / TE * D for i in range(20)])
    r = p / np.maximum(t, 1e-12)
    b10 = sorted(np.argsort(-r[:10], kind="stable")[:2].tolist()); b20 = sorted(np.argsort(-r, kind="stable")[:2].tolist())
    d = dict(ev=ev, vec20=vec[:, :20], pos=p, tok=t, ratio=r, bands10=b10, bands20=b20,
             plane10=vec[:, b10], plane20=vec[:, b20], planetop=vec[:, :2])
    if base is not None:
        for k in ("plane10", "plane20", "planetop"):
            d["cos_" + k] = np.linalg.svd(base[k].T @ d[k], compute_uv=False)
    return d

def tie(v):
    v = v.copy(); v[HALF:RD] = v[:HALF]; return v

def randO(g, k):
    q, r = np.linalg.qr(g.normal(size=(k, k))); return q * np.sign(np.diag(r))

I = np.eye(DH)
def gauge(kind, seed=None, a=0.8):
    """A, B with Q->QA, K->K A^-T, V->VB, O->O B^-T"""
    A = np.broadcast_to(I, (L, H, DH, DH)).copy(); B = A.copy()
    if kind in ("diag", "diag_qk", "diag_ov", "old_diag"):
        g = np.random.default_rng(seed)
        for l in range(L):
            for h in range(H):
                q = np.exp(g.uniform(-a, a, DH)); o = np.exp(g.uniform(-a, a, DH))
                if kind != "old_diag": q = tie(q)
                if kind != "diag_ov": A[l, h] = np.diag(q)
                if kind != "diag_qk": B[l, h] = np.diag(1 / o)     # original: O*o, V/o
    elif kind == "orthogonal":
        g = np.random.default_rng(seed)
        for l in range(L):
            for h in range(H):
                M = np.eye(DH)
                for j in range(HALF):
                    th = g.uniform(0, 2 * np.pi); c, s = np.cos(th), np.sin(th)
                    M[np.ix_([j, j + HALF], [j, j + HALF])] = [[c, -s], [s, c]]
                M[RD:, RD:] = randO(g, DH - RD); A[l, h] = M; B[l, h] = randO(g, DH)
    elif kind in ("balanced", "balanced_ov", "old_balanced"):
        for l in range(L):
            for h in range(H):
                q, k, o, v = W.Q[l, h], W.K[l, h], W.O[l, h], W.V[l, h]
                _, vn = rw_pca._balanced_pair(o, v)
                B[l, h] = torch.linalg.lstsq(v, vn).solution.numpy()
                if kind == "old_balanced":
                    qn, _ = rw_pca._balanced_pair(q, k); A[l, h] = torch.linalg.lstsq(q, qn).solution.numpy()
                if kind == "balanced":
                    M = np.zeros((DH, DH))
                    for j in range(HALF):
                        ix = [j, j + HALF]
                        s = float(torch.sqrt(torch.linalg.norm(k[:, ix]) / torch.linalg.norm(q[:, ix]))); M[j, j] = M[j + HALF, j + HALF] = s
                    qn, _ = rw_pca._balanced_pair(q[:, RD:], k[:, RD:])
                    M[RD:, RD:] = torch.linalg.lstsq(q[:, RD:], qn).solution.numpy(); A[l, h] = M
    return A, B

P0 = {k: [getattr(b.attn, k).detach().clone() for b in model.blocks] for k in ("W_Q", "W_K", "W_V", "W_O", "b_Q", "b_K", "b_V")}
def factors(A, B):
    A = torch.from_numpy(A); B = torch.from_numpy(B)
    Ait = torch.linalg.inv(A).transpose(-1, -2); Bit = torch.linalg.inv(B).transpose(-1, -2)
    return W.Q @ A, W.K @ Ait, W.V @ B, W.O @ Bit, Ait
bQ = [x.double() for x in P0["b_Q"]]; bK = [x.double() for x in P0["b_K"]]; bV = [x.double() for x in P0["b_V"]]
def install(Q, K, V, O, A, Ait, B):
    A = torch.from_numpy(A); B = torch.from_numpy(B)
    with torch.no_grad():
        for l, b in enumerate(model.blocks):
            t = b.attn
            t.W_Q.copy_(Q[l]); t.W_K.copy_(K[l]); t.W_V.copy_(V[l]); t.W_O.copy_(O[l].transpose(-1, -2))
            t.b_Q.copy_((bQ[l][:, None] @ A[l])[:, 0]); t.b_K.copy_((bK[l][:, None] @ Ait[l])[:, 0]); t.b_V.copy_((bV[l][:, None] @ B[l])[:, 0])
def restore():
    with torch.no_grad():
        for k, v in P0.items():
            for b, x in zip(model.blocks, v): getattr(b.attn, k).copy_(x)

def nll(tok, bs=8):
    o = []
    with torch.no_grad():
        for s in range(0, len(tok), bs):
            t = tok[s:s + bs]; o.append(model_io._sequence_nll(model(t), t))
    return torch.cat(o).double().numpy()
def gain(x, block=cfg.induction_block): return x[:, :block].mean(1) - x[:, block:].mean(1)

# ---------------------------------------------------------------- stage 0
S0 = rw_pca.pooled_state(W, interface_state=iface); base = analyse(S0)
stored = np.load(f"{STORE}/rw_pca_projectors.npz"); rw = pd.read_parquet(f"{STORE}/rw_pca.parquet")
rep = {}
SS = stored[f"{short}__pooled_state"]
rep["pooled_state_rel_diff"] = float(np.linalg.norm(S0.numpy() - SS) / np.linalg.norm(SS))
rep["eigenvalue_max_rel_diff_top20"] = float(np.max(np.abs(base["ev"][:20] / stored[f"{short}__eigenvalues"][:20] - 1)))
rr = rw[(rw.model == name) & (rw.row_kind == "eigendirection")].sort_values("band").position_ratio.to_numpy(float)
rep["posratio_stored"] = rr.tolist(); rep["posratio_now"] = base["ratio"].tolist(); rep["posratio_max_rel_diff"] = float(np.max(np.abs(base["ratio"] / rr - 1)))
rep["trained_bands10"] = base["bands10"]; rep["trained_bands20"] = base["bands20"]
rep["bV_max_abs"] = float(max(x.abs().max() for x in bV)); rep["bQ_max_abs"] = float(max(x.abs().max() for x in bQ))
base_nll = nll(induction); g0 = gain(base_nll); rep["clean_induction_gain"] = float(g0.mean())
iv = pd.read_parquet(f"{STORE}/interventions.parquet"); iv = iv[iv.model == name]
rep["clean_induction_gain_stored"] = float(iv.clean_induction_gain.iloc[0])
import importlib.metadata as im
rep["env"] = dict(python=platform.python_version(), **{p: im.version(p) for p in ("torch", "transformers", "transformer-lens", "numpy", "scipy", "pandas")}, threads=torch.get_num_threads(), cuda=torch.cuda.is_available())
rep["script_sha256"] = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
rep["engine_files_sha256"] = {os.path.basename(m.__file__): hashlib.sha256(open(m.__file__, "rb").read()).hexdigest() for k, m in list(sys.modules.items()) if k.startswith("communication_transport") and getattr(m, "__file__", None)}
json.dump(rep, open(f"{out}/reproduction.json", "w"), indent=1)
np.savez_compressed(f"{out}/trained.npz", S=S0.numpy(), interface=iface.numpy(), clean_induction_nll=base_nll, **{k: np.asarray(v) for k, v in base.items()})
say({k: v for k, v in rep.items() if k not in ("posratio_stored", "posratio_now", "engine_files_sha256")})

# ---------------------------------------------------------------- stage 1
if stage in ("gauge", "all"):
    seeds20 = [101, 202] + list(range(1, 19)); seeds10 = [101, 202] + list(range(1, 9))
    todo = [("trained", None, 0.0)] + [("orthogonal", s, 0.0) for s in (1, 2, 3)] + [("balanced_ov", None, 0.0), ("balanced", None, 0.0)]
    todo += [("old_diag", 101, .8), ("old_diag", 202, .8), ("old_balanced", None, 0.0)]
    todo += [(k, s, .8) for k in ("diag", "diag_qk", "diag_ov") for s in seeds20] + [("diag", s, a) for a in (.1, .2, .4) for s in seeds10]
    if SMOKE: todo = todo[:10]
    toks = [induction[:4], position[:8]]
    model.to(torch.float64)
    def logits():
        with torch.no_grad(): return [model(t) for t in toks]
    ref = logits(); refn = [model_io._sequence_nll(x, t).numpy() for x, t in zip(ref, toks)]
    trF = lambda X: (X * X).sum((-1, -2))
    G2 = lambda X: torch.linalg.matrix_norm(X.transpose(-1, -2) @ X) / trF(X)      # ||G/trG||
    fac0 = dict(Q=W.Q, K=W.K, V=W.V, O=W.O); n0 = {k: G2(v) for k, v in fac0.items()}
    rows, hrows, big, planes, tokd = [], [], {}, {}, {}
    for kind, seed, a in todo:
        key = kind + (f"_s{seed}" if seed is not None else "") + (f"_a{a}" if kind.startswith("diag") else "")
        A, B = gauge(kind, seed, a); Q, K, V, O, Ait = factors(A, B)
        S = rw_pca.pooled_state(W, Q=Q, K=K, V=V, O=O, interface_state=iface); d = analyse(S, base)
        install(Q, K, V, O, A, Ait, B); now = logits()
        dl = [(x - y).abs().amax(-1).numpy() for x, y in zip(now, ref)]
        nn = [model_io._sequence_nll(x, t).numpy() for x, t in zip(now, toks)]
        for f, X in dict(Q=Q, K=K, V=V, O=O).items():
            cross = torch.linalg.matrix_norm(fac0[f].transpose(-1, -2) @ X) ** 2 / (trF(fac0[f]) * trF(X))
            rel = torch.sqrt((n0[f] ** 2 + G2(X) ** 2 - 2 * cross).clamp_min(0)) / n0[f]
            for l in range(L):
                for h in range(H): hrows.append((key, l, h, f, float(rel[l, h]), float(trF(X)[l, h])))
        rows.append(dict(gauge=key, kind=kind, seed=seed, amplitude=a, max_logit_diff=float(max(x.max() for x in dl)),
            max_abs_nll_diff=float(max(np.abs(x - y).max() for x, y in zip(nn, refn))), S_rel_change=float(torch.linalg.matrix_norm(S - S0) / torch.linalg.matrix_norm(S0)),
            bands10=str(d["bands10"]), bands20=str(d["bands20"]), cos10_min=float(d["cos_plane10"].min()), cos10_max=float(d["cos_plane10"].max()),
            cos20_min=float(d["cos_plane20"].min()), cos20_max=float(d["cos_plane20"].max()), costop_min=float(d["cos_planetop"].min())))
        r = rows[-1]; say(key, f"dlogit {r['max_logit_diff']:.2e} dS {r['S_rel_change']:.3e} bands {r['bands10']} cos {r['cos10_min']:.4f} | top20 {r['bands20']} {r['cos20_min']:.4f}")
        for k in ("ev", "vec20", "pos", "tok", "ratio"): planes[f"{key}__{k}"] = d[k]
        isd = "diag" in kind
        big[f"{key}__A"] = np.diagonal(A, axis1=2, axis2=3).copy() if isd else A
        big[f"{key}__B"] = np.diagonal(B, axis1=2, axis2=3).copy() if isd else B
        if kind in ("balanced", "balanced_ov", "old_balanced") or (seed in (101, 202) and kind in ("diag", "old_diag") and a == .8): planes[f"{key}__S"] = S.numpy()
        for i, w in enumerate(("induction", "position")): tokd[f"{key}__maxdlogit_{w}"] = dl[i]; tokd[f"{key}__nll_{w}"] = nn[i]
    restore(); model.to(torch.float32); restore()
    pd.DataFrame(rows).to_csv(f"{out}/gauges.csv", index=False)
    pd.DataFrame(hrows, columns=["gauge", "layer", "head", "factor", "gram_rel_change", "trace"]).to_parquet(f"{out}/per_head_factor.parquet")
    np.savez_compressed(f"{out}/gauge_matrices.npz", **big); np.savez_compressed(f"{out}/spectra_and_states.npz", **planes); np.savez_compressed(f"{out}/logit_check.npz", **tokd)

# ---------------------------------------------------------------- stage 2
if stage in ("fibre", "all"):
    assert np.array_equal(nll(induction), base_nll) or say("note: float32 baseline moved after the float64 stage", np.abs(nll(induction) - base_nll).max())
    st = iv[iv.intervention.isin(["sign_flip", "spectrum_flattening"])]
    rows, raw, gram = [], {}, []
    targets = list(dict.fromkeys(st.target));
    if SMOKE: targets = targets[:1]
    for lab in targets:
        l, h = model_io.parse_head(lab); O, V = W.O[l, h], W.V[l, h]
        Qo, Ro = torch.linalg.qr(O); Qv, Rv = torch.linalg.qr(V); U, s, Vh = torch.linalg.svd(Ro @ Rv.T); U = Qo @ U; Vv = Qv @ Vh.T
        M = O @ V.T; e = (s ** 2 / (s ** 2).sum()).numpy(); Hw = M @ M.T; Hr = M.T @ M
        att = model.blocks[l].attn; o0 = att.W_O[h].detach().clone(); v0 = att.W_V[h].detach().clone()
        def run(kind, draw, On, Vn, extra):
            Mn = On @ Vn.T; dis = float(torch.linalg.matrix_norm(Mn - M) / torch.linalg.matrix_norm(M))
            with torch.no_grad(): att.W_O[h].copy_(On.T); att.W_V[h].copy_(Vn)
            x = nll(induction)
            with torch.no_grad(): att.W_O[h].copy_(o0); att.W_V[h].copy_(v0)
            g = gain(x); dam = 1 - g.mean() / g0.mean()
            raw[f"{lab}__{kind}__{draw}__nll"] = x
            rows.append(dict(target=lab, kind=kind, draw=draw, displacement=dis, damage=float(dam),
                writer_gram_change=float(torch.linalg.matrix_norm(Mn @ Mn.T - Hw) / torch.linalg.matrix_norm(Hw)),
                reader_gram_change=float(torch.linalg.matrix_norm(Mn.T @ Mn - Hr) / torch.linalg.matrix_norm(Hr)), **extra))
        def stored_d(k): return float(st[(st.target == lab) & (st.intervention == k)].fraction_gain_destroyed.iloc[0])
        run("flip", 0, -O, V, dict(stored=stored_d("sign_flip")))
        Of, Vf, info = flatten_ov_factors(O, V, cfg.support_rtol); run("flatten", 0, Of, Vf, dict(stored=stored_d("spectrum_flattening")))
        delta = rows[-1]["displacement"]; root = torch.sqrt(s)
        def rot(seed, dl):
            th = 2 * np.arcsin(dl / 2); pm = np.random.default_rng([seed, l, h]).permutation(DH); R = np.eye(DH)
            for i in range(0, DH, 2):
                x, y = pm[i], pm[i + 1]; c, q = np.cos(th), np.sin(th); R[np.ix_([x, y], [x, y])] = [[c, -q], [q, c]]
            return U * s, Vv @ torch.from_numpy(R).T
        for sd in (1, 2, 3, 4): run("rotation_matched", sd, *rot(sd, delta), {})
        for dl in (.25, .5, 1., 1.5):
            for sd in (1, 2): run(f"rotation_{dl}", sd, *rot(sd, dl), {})
        want = delta ** 2 / 4
        for sd in (1, 2, 3, 4):
            g = np.random.default_rng([100 + sd, l, h]); pm = g.permutation(DH); F = np.zeros(DH, bool); acc = 0.
            for i in pm:
                if acc + e[i] <= want: F[i] = True; acc += e[i]
            best = True
            while best:                                          # single swaps or toggles that bring the energy closer
                best = False; c0 = abs(e[F].sum() - want)
                for i in g.permutation(DH):
                    F[i] ^= True
                    if abs(e[F].sum() - want) < c0 - 1e-6: best = True; break
                    F[i] ^= True
            E = torch.from_numpy(np.where(F, -1., 1.)); run("signs_matched", sd, U * root * E, Vv * root, dict(n_flipped=int(F.sum()), energy_flipped=float(e[F].sum()), energy_wanted=float(want), flipped=json.dumps(np.nonzero(F)[0].tolist())))
        raw[f"{lab}__singular_values"] = s.numpy()
        t = pd.DataFrame(rows); t = t[t.target == lab]
        say(lab, f"delta {delta:.3f} flat {t[t.kind=='flatten'].damage.item():+.4f} (stored {t[t.kind=='flatten'].stored.item():+.4f}) flip {t[t.kind=='flip'].damage.item():+.4f} ({t[t.kind=='flip'].stored.item():+.4f}) rot {t[t.kind=='rotation_matched'].damage.round(4).tolist()} signs {t[t.kind=='signs_matched'].damage.round(4).tolist()} disp {t[t.kind=='signs_matched'].displacement.round(3).tolist()}")
    raw["clean__nll"] = base_nll
    pd.DataFrame(rows).to_csv(f"{out}/fibre_arm.csv", index=False); np.savez_compressed(f"{out}/fibre_nll.npz", **raw)
say("done")
