# Beyond the Communication Map: Polar Factorization and Gram-Invisible Causal Structure in Transformers

*An exact trace identity, a polar lift, and a causal test of the degrees of freedom that Gram statistics discard*

John Zachary Fitch (zack@internetuniverse.org) · ORCID [0009-0007-7953-1531](https://orcid.org/0009-0007-7953-1531)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25741047.svg)](https://doi.org/10.5281/zenodo.25741047)

**DOI:** [10.5281/zenodo.25741047](https://doi.org/10.5281/zenodo.25741047) (all versions; resolves to the latest). Release `v1.0.0` is archived as [10.5281/zenodo.25741048](https://doi.org/10.5281/zenodo.25741048).

The paper is [`paper/communication-transport.pdf`](paper/communication-transport.pdf), 43 pages. This repository also has its LaTeX source, and the outputs and code of its experiments.

## Abstract

Wang’s communication map takes a writer and a reader in a transformer, for example two attention heads, and scores the pair from the weights alone. The score is a coupling coefficient C between 0 and 1. We show what C is geometrically, and we test what it leaves out. Every writer and every reader has a Gram matrix, which says how strongly it writes or reads along each direction of the residual stream. Scale the two Grams to trace one, and call them q̂ for the reader and K̂ for the writer. They are positive semidefinite matrices, that is, points in the closed cone of the Jordan algebra J = Sym(d). Put S = P(q̂<sup>1/2</sup>)K̂, which for matrices is q̂<sup>1/2</sup>K̂q̂<sup>1/2</sup>. We prove C<sup>2</sup> = tr S for arbitrary positive semidefinite Grams. On the open cone, where both Grams are invertible, the pair operator factors as P(q̂<sup>1/2</sup>)P(K̂<sup>1/2</sup>) = P(S<sup>1/2</sup>)𝒰. Here 𝒰 ∈ Aut(J) is a rotation, and C<sup>2</sup> does not depend on it. So information is lost in two steps. The map from operators to Grams discards the fiber orientation, which tells apart the operators with the same Gram, and the scale. The map from the polar data to a trace discards the shape of S and its intrinsic rotation. If the writer is rotated at random, by the Haar law of the automorphism group, we recover the map’s chance level 1/rank J and its covariance coefficient 1/dim J<sub>0</sub> times the two centered purities.

In the experiments, a Gibbs–Hessian energy separates sign flips, which no Gram can see, from flattening a head’s spectrum and from deleting a plane of the stream. If we reverse the sign of a head’s OV matrix, every Gram and every coupling stays the same, yet up to 92.3% of the induction gain is destroyed. On the two Pythias, moves that keep the same Gram but are only as large as the flattening usually do as little damage as the flattening does. So the effect of the flip reflects its size as well as its direction. In two models the selected V-channel paths are more coherent, in their compact (rotation) part and in their order, than the medians of all twelve surrogate draws of the full pipeline. Twelve draws support rank bounds, not tail estimates. Calibrated searches find no community-specific Lie algebra. The pooled RW-PCA matrix, and the positional plane selected from it, change under factor gauges that leave the model function fixed. The positional plane deleted here is not selectively critical for induction.

## The paper

| Path | What it is |
|---|---|
| `paper/communication-transport.pdf` | the paper |
| `paper/communication-transport.tex` | its LaTeX source |
| `paper/BUILD.md` | how to make the numbers, checks and figures again |
| `paper/reconcile.py`, `paper/constants.json` | the script that computes the headline constants from the tables, and its output |
| `paper/verify_review.py` | the checks made after a review |
| `paper/make_figures.py`, `paper/figures/` | the figures and the script that draws them |
| `paper/gauge-rotary-2026-12-22/` | the second run, on 22 December 2026: plan, scripts, logs, tables and summaries |

The second run saved 16 arrays, about 190 MB. They are attached to [release `v1.0.0`](https://github.com/johnzfitch/communication-transport/releases/tag/v1.0.0) as `gauge-rotary-arrays.zip`. The archive on Zenodo does not have them, and it has only the Git LFS pointers of the NPZ files in the root folder. In the two scripts `run_gauge.py` and `composite_state.py` only the default folder of the package `communication_transport` was changed after the run, so that they find it in this repository.

## The experiments of 28 August 2026

The root folder contains the complete output of the communication-transport experiments run on 2026-08-28 for:

- `EleutherAI/pythia-70m`
- `EleutherAI/pythia-160m`
- `gpt2`

The run completed without recorded execution errors (13/13 package tests pass). This run includes the full null-and-control battery: five algebra surrogate families with matched random-plane baselines at every stratum, full-pipeline spectrum-preserving triangle surrogates, identity/token-permuted/bootstrap/outlier layer-transport controls, an aggregate Thomas-Wigner arm on pooled states with genuine common support, a 150-triple co-ablation census with grouped splits, task-relevant survival projectors, per-role intervention labels, and an automatic external-anchors table.

Start with [report2.md](report2.md) for the full written results, or [report.md](report.md) for the machine-generated section summary and the Wang external-anchors table. The Parquet tables carry the row-level data and the NPZ files the numerical arrays.

Large NPZ artifacts are stored with Git LFS. Install Git LFS before cloning:

```powershell
git lfs install
git clone https://github.com/johnzfitch/communication-transport.git
```

The exact run settings are in [config.json](config.json), and [observations.json](observations.json) provides the machine-readable observation summary.

## Experiment runtime

The Python source used for the run is included in
[`communication_transport/`](communication_transport/). The captured Python and
package versions are in [`runtime-environment.txt`](runtime-environment.txt).
Generated Python bytecode and test caches are intentionally excluded.

## Debug profile run

[`debug_run2/`](debug_run2/) holds the small debug-profile smoke run of the same
pipeline (pythia-70m only, reduced corpora and caps, identical formulas and
output schema), kept for quick schema inspection without the full artifacts.

## Lean proofs

Results of this paper are proved in Lean 4 with Mathlib, in [`lean/CommunicationTransport`](https://github.com/johnzfitch/lean-proofs/tree/main/lean/CommunicationTransport) of the repository [`lean-proofs`](https://github.com/johnzfitch/lean-proofs). The `README.md` there says which statements are proved, where the formal statement differs from the paper, and what is not formalized.

## The source

The LaTeX source uses Etch & Sketch, my own LaTeX style, which is not public. So the PDF in this repository is the reference copy, and the source is here to be read.

## Use of AI

The paper says in its text what language models did in this work.

## License

The paper, its figures, the stored outputs and the data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code is under the MIT License. See [`LICENSE`](LICENSE).
