# Genesis EEG

Extends the Genesis mobility benchmark in this repository to public motor-imagery EEG. Loaders and scoring live in this folder; they import this repo's `genesis` package and do not reimplement the 47/125 definitions.

Interactive visualizer: [Genesis EEG: occupancy against the 47/125 gate](https://cursor.com/canvas/store-699d2208-17d6-456e-9165-2b5c8dec24ec/2667f23d-df91-4cb3-92f2-6c1ed4dc4d86)

## Definitions (reused from `genesis/`, not reimplemented)

- Fractal intent signature: `genesis/fractal.py` (Higuchi, Katz, Petrosian, DFA per channel in mu 8–13 / beta 13–30 / broad 8–32 Hz, plus Grassberger–Procaccia D2)
- `OMEGA_C = 47/125 = 0.376`, `CoherenceProjection` (Fisher), `occupancy(x) = |Px|²/|x|²`, gate `occupancy >= 47/125`: `genesis/coherence.py`
- Preprocessing as in `benchmark/run.py`: 8–32 Hz, 128 Hz; 5-fold stratified CV (`random_state` 47)

Occupancy is always out-of-fold (scaler and projection fitted on training trials only).

## Datasets

| key | source | how it is fetched |
|---|---|---|
| BNCI2014_001 | MOABB (BCI Competition IV 2a), left vs right hand | `moabb` (1.7.2 pulls it from NEMAR nm000139) |
| ds005342 | OpenNeuro ds005342 v1.0.3, sit-to-stand MI vs idle, CC0, all 32 subjects, doi:10.18112/openneuro.ds005342.v1.0.3. PRIMARY analysis (`ds005342`) = offline cues only (first 90 cues of each of the two parts, 180 trials); SECONDARY (`ds005342_allcues`) = all cues incl. 60 online | `openneuro-py`, one subject per call (~70 MB) |
| nm000309 | NEMAR nm000309 v1.0.1, PardoGarcia2026, chronic MCA stroke, pinch vs fist, CC-BY-4.0, doi:10.82901/nemar.nm000309. All 18 subjects, ses-0pre, treated as stroke per `participants.tsv`; the dataset README instead calls sub-11..18 healthy controls (conflict, kept as `readme_group`). Streamed: each EDF is deleted after scoring | annex pointer from github.com/nemarDatasets/nm000309, object from the public NEMAR S3 bucket, SHA-256 verified (~140–170 MB per recording) |
| synthetic | MOABB FakeDataset noise | SYNTHETIC, a chance baseline only |

## Run

From this directory (`eeg/`):

```
python3 -m venv venv && venv/bin/pip install -r ../requirements.txt matplotlib openneuro-py
# or pin the versions used for the committed results:
# venv/bin/pip install -r requirements-lock.txt
venv/bin/python run_genesis.py --dataset BNCI2014_001 --subjects 1 2 3
venv/bin/python run_genesis.py --dataset ds005342 --subjects $(seq 1 32)
venv/bin/python run_genesis.py --dataset nm000309 --subjects $(seq 1 18)   # streams, deletes each EDF after scoring
venv/bin/python run_genesis.py --dataset synthetic
venv/bin/python run_genesis.py --aggregate                              # results.csv, summary_by_dataset.csv, summary.png, viz_data.json
venv/bin/python gate_analysis.py                                        # pass-vs-fail accuracy gaps, Wilcoxon tests
```

Outputs: `results/results.csv`, `results/summary_by_dataset.csv`, `results/gate_analysis.csv`, `results/summary.png`, `results/viz_data.json` (full per-trial and per-channel data), `results/runs/*.json`. Raw EEG stays in `data/` (not committed).

## Results (committed in `results/`)

| Dataset | Recordings | Mean occupancy (range) | At or above 0.376 | Higuchi FD | Accuracy gap, passing minus failing |
|---|---|---|---|---|---|
| BNCI2014_001 | 6 | 0.383 (0.372–0.394) | 5 of 6 | 1.840 | +0.008 (3 of 6, p=0.42) |
| ds005342 offline (primary) | 32 | 0.360 (0.335–0.406) | 1 of 32 | 1.785 | +0.091 (30 of 32, p=1.3e-8) |
| ds005342 all cues (secondary) | 32 | 0.362 (0.327–0.402) | 2 of 32 | 1.784 | +0.092 (30 of 32, p=2.1e-7) |
| nm000309 stroke, ses-0pre | 18 | 0.376 (0.353–0.398) | 11 of 18 | 1.852 | −0.050 (6 of 18, p=0.94) |
| Synthetic noise (labeled) | 3 | 0.377 (0.368–0.385) | 2 of 3 | 1.934 | +0.069 (3 of 3, p=0.13) |

Across the 56 primary real recordings (BNCI, ds005342 offline, nm000309), mean occupancy is 0.368. Label-shuffled controls average 0.375 (0.360–0.417).

## Caveat

Genesis' own ledger marks the claim that occupancy-gated trials decode better as FALSIFIED (E47-Kartekeya [`ledger/FAILURE_LEDGER.md`](https://github.com/nicholaskouns-create/E47-Kartekeya/blob/main/ledger/FAILURE_LEDGER.md), F-008: 0.603 vs 0.592, p=0.285, pre-registered on Liu2024). This extension reports occupancy and gate pass/fail as measurements. `gate_analysis.py` adds an exploratory, not pre-registered pass-minus-fail accuracy gap: positive on ds005342 (+0.091, 30 of 32), negative on nm000309 (−0.050), near zero on BNCI (+0.008). The ds005342 gap survives class adjustment, but the analysis was run after the fact, on one dataset, and occupancy is measured in the same Fisher-selected coordinates the decoder uses. Mixed signs, so gating stays unvalidated.

## Backlinks

- Public App Index: https://gem-sunny-beacon-mountain.grok.me/
- Instruments: https://nicholaskouns-create.github.io/instruments/
- E47 Identity: https://nicholaskouns-create.github.io/e47-identity/
- E47-Kartekeya: https://github.com/nicholaskouns-create/E47-Kartekeya
