# Function-preserving gauge rerun and fixed-Gram arm: plan

Written 2026-12-22, before the first run. The scripts here are new code written on that date (they are not the
code of `full_run2`), and they import the original modules read-only from `albert-engine/communication_transport`
where a formula has to be the same.

## Why
In `full_run2` the diagonal rebalancing used an independent scale on every head coordinate, and the balanced gauge
applied QR/SVD to W_Q, W_K. On Pythia a query-key score is x^T W_Q R W_K^T y, with R the relative rotation on
coordinates i and i+8 (i < 8) and the identity on coordinates 16..63. Those rewritings do not commute with R, so they
change the model. Question: do rewritings that keep the function move S_RW and the selected plane?

## Models
EleutherAI/pythia-70m at a39f36b100fe8a5377810d56c3f4789b9c53ac42 and EleutherAI/pythia-160m at
50f5173d932e8e61f858120bcb800b97af589f46, safetensors, loaded through TransformerLens with the original settings
(fold_ln, center_writing_weights, center_unembed). gpt2 is not rerun: it has no rotary score, so its original gauges
already keep the function. All heads: 48 and 144. CPU, 4 threads. Weight geometry in float64.

## Step 0: reproduction
Old environment is gone. Compare with stored full_run2 before anything else: pooled state, its eigenvalues, PosRatio
of the top 20 bands, selected bands of the four old gauges, clean induction gain, and the damage of the stored sign
flips and flattenings. Any mismatch is reported in the paper.

## Step 1: gauges
Q -> Q A, K -> K A^{-T}, b_Q -> b_Q A, b_K -> b_K A^{-T}; V -> V B, O -> O B^{-T} (columns), b_V -> b_V B.
A must commute with every R; B is free.
- `trained`.
- `orthogonal` control, seeds 1..3: B in O(64), A = plane rotations plus O(48). S_RW must not move at all.
- `diag` a=0.8, seeds 101, 202 and 1..18 (20): B entries exp(U(-a,a)) independent; A the same but with one value per
  rotary plane. Same generator and draw order as the original, so seeds 101 and 202 differ from the old gauges only in
  the tied entries.
- `diag_qk`, `diag_ov`: the same 20 seeds, one half at a time.
- `diag` at a = 0.1, 0.2, 0.4, ten seeds each (101, 202, 1..8).
- `balanced_ov`: the original QR/SVD balancing on O, V; Q, K untouched.
- `balanced`: that, plus the QR/SVD balancing of the 48 pass-through coordinates and one positive scale per rotary
  plane that equalises the Frobenius norms of the plane's Q and K columns.
- `old_diag_101`, `old_diag_202`, `old_balanced`: the original ones, for reproduction. Expected to change the logits.

## Function check
float64 logits of the rewritten model against the trained one, on 4 induction sequences (257 tokens) and 8 position
sequences (128 tokens). A gauge counts as function-preserving if the largest absolute logit difference is <= 1e-8.
Only those enter the verdict.

## What counts as gauge dependence
- The matrix: ||S_g - S||_F/||S||_F above 1e-6, with the orthogonal control below 1e-10.
- The plane (top-ten PosRatio rule, as in the original gauge arm): smallest principal cosine to the trained plane
  below 0.9. Reported for every gauge as count out of the seeds, median and range. Band-index changes are reported
  separately, since an index can change while the plane stays.
- Also reported: the same for the top-twenty rule and for the top-eigenvalue plane.
All seeds are reported. No gauge is dropped for its result.

## Step 2: fixed-Gram arm (Section 6.3), induction gain only
Natural-text loss is not measured: that corpus is not on this machine. Heads: the ten stored targets of each model.
M = O V^T = U Sigma V^T, rank 64.
- `flatten` and `flip`: as in the original.
- `rotation`: M(theta) = U Sigma R(theta) V^T, R rotating random pairs of the 64 support coordinates by the same angle;
  relative displacement 2 sin(theta/2). Keeps MM^T. Four pairings (seeds 1..4) at the displacement of that head's
  flattening; two pairings (1, 2) at displacements 0.25, 0.5, 1.0, 1.5.
- `signs`: M = U Sigma E V^T with E diagonal +-1. Keeps both MM^T and M^T M. The flipped set is chosen at random and
  adjusted to give the flattening's displacement as closely as possible, 2 sqrt(flipped energy fraction). Four draws.
Readout: fraction of the clean induction gain destroyed, 32 sequences, float32, as in the original.
Comparison: per head, median |damage| of the size-matched fixed-Gram moves against |damage| of flattening.

## What is saved
Per gauge: the gauge matrices or their entries, all eigenvalues of S, the top 20 eigenvectors, PosRatio terms, planes,
per-head and per-factor change of the normalised Gram, per-token largest logit difference and NLL. The full S for the
named gauges. Position-averaged activations. Tokens. Per-sequence induction gains and per-token NLL for every
intervention, and the seeds and energies of each fixed-Gram draw. Not saved: logits (about 0.8 GB per gauge in
float64, regenerable from the saved gauges and the pinned weights) and the weights (public, hashes recorded).

---
## Deviations and additions (written after the plan, 2026-12-22)
- The first environment had transformer-lens 4.5.0, which no longer has `HookedTransformer`; the script stopped at
  import. The environment was rebuilt with the versions the paper records (torch 2.13.0, CPU build; transformers
  5.15.0; transformer-lens 3.8.0; numpy 2.5.2; scipy 1.18.0; pandas 3.0.5), on Python 3.13.14 instead of 3.14.6.
- A smoke test (70m, nine gauges and the trained state, one head of the fixed-Gram arm) ran before the full run, with
  the same script. Nothing in the plan or the script was changed after seeing it. The full run repeats those cases.
- `signs`: the flipped energy is adjusted by single toggles, so the displacement can miss the target (median 1.4%, at most 19%, over 5% in 16 of 80 draws)
  when a head has few small singular values. The achieved displacement is in `fibre_arm.csv`.
- `composite_state.py` was written after the 70m gauge results were known. It is exploratory and not part of the plan.
- `raw/environment.txt` and `raw/source_hashes.txt` (the imported albert-engine modules and these scripts) were written after the run finished, not by it.
