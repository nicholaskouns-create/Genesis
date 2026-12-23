<!-- E47-FORMAL-AUDIT-20261202 -->
> **[Lean 4 × Coq/Rocq Formal Proof Audit · 2026-12-02](https://nicholaskouns-create.github.io/Identity/site/proof/lean-coq/#audit-20261202)** — [Timestamped full Unicode white paper, source inventory, diagrams and compiler-evidence boundaries](https://github.com/nicholaskouns-create/Identity/blob/main/docs/FORMAL_PROOF_ATLAS.md). Maintained in Identity as one shared audit; local formal sources remain independent.

> ⚛️ **[E₄₇ Φ₄ LIVE QUANTUM CIRCUIT](https://nicholaskouns-create.github.io/qsvt-phi4/)** · [Full 125D → 250D → 500D circuit](https://nicholaskouns-create.github.io/E47-Kartekeya/interfaces/qsvt-phi4-circuit/) · [Exact complementary factorization + reproducible NumPy certificate](https://github.com/nicholaskouns-create/E47-Kartekeya/tree/main/research/e47/qsp_phi4). Shared derivation; no independent application benchmark inferred.

# Genesis

> **The paper:** N. S. Kouns, [Moment selection in tensor powers of SU(2) representations: Fibonacci–Lucas carriers and a Pell ladder](https://doi.org/10.5281/zenodo.25579297), preprint, 2026. DOI 10.5281/zenodo.25579297.

> **Current license:** [All Rights Reserved](LICENSE) for owned original material. No new reuse permission, except for the proof files. Earlier licenses and third-party/public-domain rights remain unaffected.
>
> **Proof files are open:** the Lean and Coq proofs here are licensed under [Apache 2.0](LICENSE-PROOFS). Use them, share them and build on them.


> **Current licensing:** [All Rights Reserved](LICENSE) for original material owned by Nicholas Shane Kouns. No new reuse permission is granted, except for the proof files. Previously granted licenses and third-party/public-domain rights remain unaffected.


**Does the Genesis intent decoder read the intention to move from the brain better than the decoders
brain–computer interfaces use today?**

This repository answers that question with an open benchmark that anyone can rerun. It uses public EEG
recorded from 50 people in the first days after a stroke, and from 9 healthy people.

It began in Flatwoods, Kentucky, when a twelve-year-old wanted to help his friend Lonnie Lane move his
paralyzed side again. Rancho Los Amigos wrote back with a report on correcting foot drop by stimulating
the peroneal nerve. That idea is now a standard device. This is the test of the next one.

## What is tested

Project Genesis proposes a Bio-Recursive Mobility Network. Its Recursive Intelligence Engine reads motor
intent as fractal recursion signatures of brain signals. The August 2026 restoration architecture adds
a projection into an invariant subspace of occupancy Ωc = 47/125, a residual, and a gate. Both steps
are made measurable here:

| step | in this benchmark |
|---|---|
| Fractal intent signature | Higuchi, Katz and Petrosian fractal dimensions and the DFA exponent of every channel, in the mu (8–13 Hz), beta (13–30 Hz) and 8–32 Hz bands, plus the Grassberger–Procaccia correlation dimension |
| Normalize | each feature standardized on the training trials |
| Project into the invariant subspace | keep the 47/125 of directions with the highest Fisher criterion. P is the orthogonal projector, x = Px + (I − P)x, and the contraction I − εK² with K = I − P converges to P |
| Decode | shrinkage LDA on Px |
| Gate | pass when the occupancy \|Px\|²/\|x\|² ≥ 47/125, which is exactly the chance occupancy of a 47-of-125 subspace |

The baselines are CSP + LDA and Riemannian tangent space + logistic regression, the standard
motor-imagery pipelines of the MOABB benchmark. The ablations test the fraction and the
projection: fractions 0.25 and 0.50, no projection, an unsupervised (variance) projection, and the
correlation dimension alone.

A literal 125-site E47 embedding is not used, because no principled map exists from EEG channels to
the sites of V₂⊗V₂⊗V₂. The benchmark tests what carries over to a decoder: the occupancy fraction, the
projection and residual, and the gate.

## Hypotheses, written down before any real recording was seen

Primary data: **Liu2024**, 50 acute stroke patients, left- versus right-hand motor imagery (29
channels, 40 trials each). Secondary: **BNCI2014_001** (BCI Competition IV 2a), 9 healthy
participants.

All decoders see the same epochs: band-passed 8–32 Hz and resampled to 128 Hz. The score is ROC-AUC
from MOABB's within-session 5-fold cross-validation per subject and session, where 0.5 is chance. The
tests are MOABB's paired one-sided tests (permutation below 20 subjects, Wilcoxon from 20), with a
Bonferroni correction.

- **H1.** The Genesis decoder scores higher than CSP + LDA and higher than tangent space + LR (α = 0.05/2 each).
- **H2.** The 47/125 fraction scores higher than fractions 0.25 and 0.50 and higher than no projection (α = 0.05/3 each).
- **H3.** Within the Genesis decoder, trials that pass the occupancy gate are classified correctly
  more often than trials that fail it (one-sided Wilcoxon across subjects, α = 0.05).

A hypothesis that fails is reported as failing. This follows the August monograph's own falsification
criterion: the architecture fails its translation if the projected state does not predict
functional performance.

## Follow-up: does fractal shape add anything on top of power?

H1–H3 failed, and the reason is visible in the measures. Every fractal measure is unchanged when a
signal is scaled (tested), while imagining a hand movement mostly changes the size of the mu and beta
rhythms. The follow-up therefore asks whether shape adds information to size. These hypotheses were
written down before the follow-up was run.

Each pair below differs only by the fractal intent signature. Both decoders in a pair use the same
channels, bands, standardization and shrinkage LDA, on the same data, evaluation and statistics as
above.

- **H4.** Band power + fractal shape scores higher than band power alone (log power, mu / beta / 8–32 Hz, every channel).
- **H5.** Tangent space + fractal shape scores higher than tangent space alone (Riemannian covariance features).

Each test is one-sided at Bonferroni α = 0.05/2. The summary also reports the mean ΔAUC with a 95%
bootstrap interval over subjects, and in how many subjects the signature helped.

## Results

GitHub Actions writes them to [`results/summary.md`](results/summary.md) (H1–H3) and
[`results/shape-on-power/summary.md`](results/shape-on-power/summary.md) (H4–H5), along with the
per-subject scores, the statistics and the gate analysis.

## Run

```
pip install -r requirements.txt
python -m pytest -q        # measures, projector and contraction identities, synthetic motor imagery, MOABB end to end
python -m benchmark.run    # downloads Liu2024 and BNCI2014_001, writes results/
python -m benchmark.run --suite shape-on-power --out results/shape-on-power
```

`python -m benchmark.run --datasets fake` checks the whole pipeline without downloading anything.
GitHub Actions runs each suite once and skips any suite whose results are already committed; delete
a suite's `summary.json` to run it again.

## Layout

```
genesis/fractal.py      fractal intent signatures (per channel and band), cached per trial
genesis/coherence.py    projection at 47/125, residual, contraction, occupancy gate
genesis/power.py        log band power, the size the fractal measures cannot see
genesis/pipelines.py    the Genesis decoder, its ablations, the standard decoders, the follow-up pairs
benchmark/run.py        MOABB evaluation, statistics, gate analysis, summary
tests/                  tests that need no download
results/                written by GitHub Actions
```

## Credits

Project Genesis and the Kouns–Killion framework: Nicholas Shane Kouns. Benchmark: Claude (Anthropic),
19 October 2026.

Data and methods:
- *An EEG motor imagery dataset for brain computer interface in acute stroke patients*, Scientific Data, 2024, doi:10.1038/s41597-023-02787-8
- BCI Competition IV dataset 2a
- MOABB: Jayaram and Barachant, *MOABB: trustworthy algorithm benchmarking for BCIs*, 2018
- Fractal dimension decoding of motor imagery in ALS, PMC5539553

[The E₄₇ spectral kernel · formalism and verification](e47-spectral-kernel/README.md)


<!-- FUN-WITH-EINSTEIN-2026 -->
### 🪐 Fun With Einstein · Interactive spectral & quantum lab

[Launch Fun With Einstein](https://nicholaskouns-create.github.io/fun-with-einstein/) · [Source & Python/Lean/Coq proof modules](https://github.com/nicholaskouns-create/E47-Kartekeya/tree/main/docs/fun-with-einstein) · [CI compiler status](https://github.com/nicholaskouns-create/E47-Kartekeya/actions/workflows/fun-with-einstein.yml).

Fivefold C₅ eigenvalue ratio = φ⁻²; 125D Casimir E₄₇ projector; 250D quantum-ancilla probability α=47/(125φ²); stationary Einstein-equation recovery. Spectral simulation and gravitational statements have different evidence classes.
<!-- /FUN-WITH-EINSTEIN-2026 -->


---

### Interactive E₄₇ spectral geometry (computed)

[**Open the standalone E₄₇ 3D visualizer**](./e47-geometry/index.html) · [**Open on GitHub Pages**](https://nicholaskouns-create.github.io/Genesis/e47-geometry/)

An additive, mobile-friendly research instrument showing the 125-site product-spin lattice, the exact 47-dimensional projector-density field (125 rational samples with denominator 315), five orthogonal axial slices, the seven SU(2) spectral sectors, optimal contraction Γ* = I − K²/99144 and the five-stage exact polynomial projector. The volumetric embedding is a coordinate visualization, not a claim that E₄₇ is a physical three-dimensional solid. No existing instruments are replaced.


<!-- ΩBA-PROOF-LINK-20261124 -->
### ΩBA · First-Principles Triadic Contraction and E₄₇ Continuity

[**Open the light-mode interactive ΩBA proof plate**](https://nicholaskouns-create.github.io/omega-ba/) · [Local Unicode derivation](omega-ba/README.md) · [Executable NumPy validation](omega-ba/omega_ba_validation.py) · [Local interactive page](omega-ba/index.html).

A mathematical three-stage alignment → binding → commitment map (𝒪=A∘B∘Ω), Banach strict-contraction proof with explicit assumptions, and a distinct E₄₇ spectral complement contraction (125→47, rate 15/17). Python tests and evidence boundaries are supplied; acoustic, biological and retrocausal effects are not asserted.
<!-- /ΩBA-PROOF-LINK-20261124 -->

<!-- E47-RELATED-REPOS:BEGIN -->
## Related E47 repositories

**Hub:** [E47-Kartekeya](https://github.com/nicholaskouns-create/E47-Kartekeya) holds the canonical E47 kernel, certificates and tests; start there for authority on definitions. Its [Repository constellation](https://github.com/nicholaskouns-create/E47-Kartekeya#repository-constellation) table is the master index of this family.

- [E47-Kartekeya](https://github.com/nicholaskouns-create/E47-Kartekeya) — Hub: finite E47 kernel, certificates, tests, City runtime, Q5 packing ledger
- [Identity](https://github.com/nicholaskouns-create/Identity) — Research laboratory: Lean 4 / Coq proof certificates, LERI, Mnemosyne
- [nicholaskouns-create.github.io](https://github.com/nicholaskouns-create/nicholaskouns-create.github.io) — Root GitHub Pages site, README router and cross-repository vestibule
- [tower](https://github.com/nicholaskouns-create/tower) — Fibonacci–Lucas tower research environment (in-browser runner and receipts)
- [Time](https://github.com/nicholaskouns-create/Time) — E47 Quantum Clock: phase readout, protected clock memory, networked dynamics
- [Radar](https://github.com/nicholaskouns-create/Radar) — Grid × Radar multimodal live observatory and optical–radar atlas
- [E47-Electroweak-Identities](https://github.com/nicholaskouns-create/E47-Electroweak-Identities) — Frozen E47 electroweak identities and mass-ladder recovery
- [E47-Foundry-Lifetime-Intersection](https://github.com/nicholaskouns-create/E47-Foundry-Lifetime-Intersection) — Foundry Data Lifetime algebra run through the locked E47 kernel
- [auth-kernel](https://github.com/nicholaskouns-create/auth-kernel) — Authorization separation kernel (White Hats)
- [bi-a7-semimetal-proofs](https://github.com/nicholaskouns-create/bi-a7-semimetal-proofs) — Bismuth A7 cell certificates and semimetal edge proof (Python-validated)
- [Kiliani](https://github.com/nicholaskouns-create/Kiliani) — Critical dossier of the Passiones of St Kilian and the Killion–Kouns family archive

Root site: [nicholaskouns-create.github.io](https://nicholaskouns-create.github.io/).

Catalogues: [Public App Index](https://gem-sunny-beacon-mountain.grok.me/) · [Instruments](https://nicholaskouns-create.github.io/instruments/) · [E47 Identity bulletin](https://nicholaskouns-create.github.io/e47-identity/).
<!-- E47-RELATED-REPOS:END -->


<!-- E47-QEC-LINK-20261129 -->
### E₄₇ quantum error correction · linked research

[Canonical QEC proof and Python validator](https://nicholaskouns-create.github.io/E47-Kartekeya/interfaces/e47-qec/) · [Repository evidence](https://github.com/nicholaskouns-create/E47-Kartekeya/tree/main/research/e47-qec) · [Identity mirror](https://nicholaskouns-create.github.io/Identity/research/e47-qec/). Exact 47-dimensional spectral sector, an explicitly correctable isometric error family, and deterministic CPTP recovery for that specified channel. Numerical simulation, not hardware evidence; this reference is additive and independent.
<!-- /E47-QEC-LINK-20261129 -->
