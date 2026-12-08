# Compressing PatchCore memory banks - submission code package

This package accompanies the manuscript

> *Compressing PatchCore Memory Banks by 90%: Coreset-Level Accuracy with 89.0%
> Lower Retrieval Cost*

It contains the implementation, the configuration of every experiment, the
per-run artefacts of every run used in the paper, and the scripts that rebuild
Tables 3-7 and the quantitative panels of Figs. 3, 5 and 6.

The package is anonymised: it contains no author names, affiliations, e-mail
addresses or personal home directories. Compared with the working copy, the only
change is that local absolute paths were replaced by paths relative to this
directory; no algorithm or numerical routine was modified.

---

## 1. Contents

```
patchcore_light/      package used for every experiment
  config.py           YAML loader and option overrides
  data.py             dataset indexing and image loading (MVTec AD / VisA / MPDD)
  backbone.py         ImageNet-pretrained Wide-ResNet-50 feature extractor
  features.py         patch-feature extraction and caching
  memory.py           memory bank: full / random / coreset / density_aware
  retrieval.py        brute-force and coarse-to-fine nearest-neighbour search
  metrics.py          Image AUROC, Pixel AUROC, PRO
  check_data.py       dataset integrity check
  run.py              single-run driver

configs/              one YAML per experiment family (16 files)
tools/
  rev_run.py          runner: dumps per-image scores, repeats the timing five times
  rev_run_ext.py      same runner, also supporting the two refill strategies
  rev_memory.py       random_refill / coreset_refill strategies
  rev_metrics.py      vectorised PRO (value-identical to metrics.py)

scripts/
  batchA.py           main experiment grid (Table 3)
  run_b23.py          budget points 2% and 3%
  run_b23_4344.py     budget points 2% and 3%, seeds 42-44
  run_chr10.py        Coreset+HardRefill at 10%, five seeds
  g1pct_driver.py     1% and 5% budgets, five seeds
  g4_driver.py        module ablation at 1% and 10% (Table 5)
  g4b_driver.py       Random+Refill and Coreset+Refill (Table 5)
  g3_sensitivity.py   hyperparameter sweeps (Table 7)
  g2_theory.py        coverage-gap / margin measurements (Fig. 6)
  g5_stats.py         per-class DeLong + Stouffer (Table 6)
  g5_chr.py           DeLong: Ours vs Coreset+HardRefill
  g6_metrics.py       AP, F1-max and cluster analysis
  g4_validate.py      rebuilds results/g4_ablation.csv and checks for duplicates
  g4_table_remote.py  prints the ablation table
  g1_table.py         prints the main table from outputs/
  aggregate_rev.py    mean +- std, memory and timing tables
  agg_g1pct.py        1%/5% aggregates with DeLong tests

outputs/              per-run artefacts of 204 runs
  <run>/summary.csv   per-category metrics, memory, build and retrieval time
  <run>/summary.json  same, plus the effective configuration (ablation runs only)
  <run>/<class>_scores.npz
                      per-image anomaly scores, labels, five timing passes

results/              aggregated numbers behind the tables
  batchA_summary.csv      Table 3
  g4_ablation.csv         Tables 4 and 5
  g1pct_agg.json          1% / 5% budget study
  budget.json             budget curve 2%-10% (Fig. 5)
  chr10.json              Coreset+HardRefill at 10%
  g3_sensitivity.csv      Table 7
  g5_stats.csv            Table 6
  g5_chr.csv              DeLong vs Coreset+HardRefill
  g5_sign_test.csv        per-class sign test
  g6_metrics.csv          AP / F1-max
  g6_clusterability.csv   cluster-separability analysis
  theory_summary.csv      coverage-gap quantities (Fig. 6)
  pro_equivalence.json    PRO implementation check, |diff| = 0
  g0_vs_original.csv      reproduction check against the original logs

LICENSE               Apache License, Version 2.0
```

`outputs/` contains only score archives and per-category metrics. It contains no
feature caches, no logs and no benchmark images.

## 2. Environment

Measured on one NVIDIA GeForce RTX 3090 (24 GB) under Windows, CUDA 12.6:

| Item | Version |
| --- | --- |
| Python | 3.9.25 |
| PyTorch | 2.8.0+cu126 |
| torchvision | 0.23.0+cu126 |
| scikit-learn | 1.6.1 |
| NumPy | >= 1.24 |
| SciPy | >= 1.10 |

```bash
python -m venv .venv
. .venv/Scripts/activate        # Windows
pip install -r requirements.txt
```

CPU-only execution works but is far slower; the retrieval backend falls back to
NumPy when CUDA is unavailable.

## 3. Data preparation

The benchmark images are **not** redistributed; download them from the official
sources:

| Dataset | Source | Layout expected by `data.py` |
| --- | --- | --- |
| MVTec AD | https://www.mvtec.com/company/research/datasets/mvtec-ad | `mvtec_anomaly_detection/<class>/train/good/*.png`, `test/<defect>/*.png`, `ground_truth/<defect>/*.png` |
| VisA | https://github.com/amazon-science/spot-diff | `VisA_20220922/<class>/{train,test}/...` |
| MPDD | https://github.com/stepanje/MPDD | `MPDD/MPDD/<class>/{train,test}/...` |

Place them next to this README and check the structure:

```bash
python -m patchcore_light.check_data --root mvtec_anomaly_detection
```

Every YAML uses `./mvtec_anomaly_detection` as the default root. VisA and MPDD
runs pass the root at run time, exactly as in the reported experiments:

```bash
python -m patchcore_light.run --config configs/ablation_ours_gpu.yaml \
    --set dataset.root=./VisA_20220922 --set memory.ratio=0.10 \
    --device cuda --seed 42 --run-name g1_visa_ours_s42
```

## 4. Reproducing every table

All numbers below are produced by the scripts from `outputs/`; the released
`results/` files are the exact outputs of these scripts.

### Table 3 - main results at a 10% budget

```bash
python scripts/batchA.py --phase g1        # rerun the 63 main runs (slow, GPU)
python scripts/aggregate_rev.py --rev . --orig . --out results
```

`results/batchA_summary.csv` is the shipped aggregate. The per-run sources are
`outputs/g1_<dataset>_<method>_s<seed>`.

### Table 4 - retention ratios 1%, 5% and 10%

```bash
python scripts/g4_driver.py                # 1% and 10%, seed 42
python scripts/g1pct_driver.py --phase mvtec   # 1% and 5%, five seeds
python scripts/run_b23_4344.py             # 2% and 3%, seeds 42-44
```

Sources: `results/g4_ablation.csv` (1% and 10%), `results/g1pct_agg.json`
(1% and 5%), `results/budget.json` (2%-10%), and
`outputs/compression_{random,coreset}_r005_gpu` for the 5% Random and Coreset
rows of the original implementation.

### Table 5 - module ablation at 10% and 1%

```bash
python scripts/g4_driver.py
python scripts/g4b_driver.py
python scripts/g4_validate.py              # rebuilds results/g4_ablation.csv, prints PASS
```

The eight `g4_*` rows come from `outputs/g4_*`, the two refill rows from
`outputs/g4b_*`. Each run stores per-image scores, so every entry can be checked
without retraining.

### Table 6 - per-class DeLong tests

```bash
python scripts/g5_stats.py
python scripts/g5_chr.py
```

Regenerates `results/g5_stats.csv`, `results/g5_sign_test.csv` and
`results/g5_chr.csv` from the released scores. Re-running it reproduces the
shipped files byte for byte.

### Table 7 - hyperparameter sensitivity

`results/g3_sensitivity.csv` is the shipped output of

```bash
python scripts/g3_sensitivity.py
```

The sweep reuses the training feature cache, so a fresh run first rebuilds the
cache (about 1-2 h on the GPU used in the paper).

### Timing (Sections 5.1 and 5.5)

`results/timing_iqr.csv` holds the median and interquartile range computed from the
per-pass means (`pass_means`) stored in the `*_scores.npz` archives. The compressed
banks use the five passes of `g1_*_s42`; the Full bank was re-timed with five
passes into `outputs/timing_full5_mvtec_s42/` (the MPDD Full timing has three
passes, as marked in the CSV).

### Figures

| Figure | Data / command |
| --- | --- |
| Fig. 3 (gain relative to Full) | computed from `results/batchA_summary.csv` |
| Fig. 4 (qualitative heatmaps) | needs the benchmark images; the score maps are in `outputs/g1_*/<class>_scores.npz` but the original images are not redistributed |
| Fig. 5 (budget curve) | `results/budget.json` |
| Fig. 6 (bound vs measurement) | `results/theory_summary.csv`, regenerated by `scripts/g2_theory.py` |

## 5. Run naming

| Prefix | Meaning | Seeds |
| --- | --- | --- |
| `g1_` | main comparison, 10% budget | Full 42; Random 42-51; Coreset / Ours 42-46 |
| `ch10_` | Coreset+HardRefill, 10% | 42-46 |
| `g4_` | ablation variants, 1% and 10% | 42 |
| `g4b_` | Random/Coreset+Refill | 42 |
| `g1pct_` | 1% and 5% budgets | 42-46 |
| `b23_` | 2%, 3%, 5%, 6%, 8% budgets | 42-44 |
| `g0_` | reproduction against the original logs | 42 |
| `timing_full5_` | Full bank re-timed with five retrieval passes | 42 |

`g0_*` artefacts are not shipped because they duplicate `g1_*`; the comparison
is summarised in `results/g0_vs_original.csv`.

## 6. Protocol

| Item | Value |
| --- | --- |
| Backbone | ImageNet-pretrained Wide-ResNet-50, layers 2+3 |
| Input size | 224 x 224 |
| Patch feature dimension | 1536 |
| Patches per image | 784 |
| Candidate pool | 65536, stratified by training image |
| Selection subspace | 128 dimensions |
| Clusters K | 128 |
| Density / boundary shares | alpha = 0.45, beta = 0.15 |
| Quota exponents | theta = 0.5, omega = 1.0 |
| Refill fraction h | 0.15 |
| Retrieval | brute force, k = 1, image score = max over patches |
| Budget rule | full pipeline for r >= 5%, coreset + refill for r < 5% |
| Significance | per-class DeLong, Stouffer combination, 2000 bootstrap resamples |

## 7. Notes

* Datasets and feature caches are excluded for size and licensing reasons.
* Fig. 4 needs the original images, which the manuscript does not redistribute.
* See `MANIFEST.md` for provenance and the list of anonymisation edits.

## 8. Licence

The code in this package is released under the Apache License, Version 2.0; the
full text is in `LICENSE`. Copyright 2026 The Authors.

The benchmark datasets are **not** covered by this licence and remain subject to
their original terms.
