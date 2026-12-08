# MANIFEST

## Provenance

All source files, configurations and run artefacts were copied over SFTP from the
authors' experimental machine on 2026-12-08. The ten modules in `patchcore_light/`
were copied byte for byte; their SHA-256 values (first 16 hex digits) are:

| File | SHA-256 |
| --- | --- |
| `__init__.py` | `f2dd70362b753509` |
| `backbone.py` | `34019e5f6f204c79` |
| `check_data.py` | `1236873a911f8d95` |
| `config.py` | `c40dab551692757b` |
| `data.py` | `969ddc427269498d` |
| `features.py` | `0fbbc7aadf4175a5` |
| `memory.py` | `d33f370fabe1e76d` |
| `metrics.py` | `a0de6f9bed403e79` |
| `retrieval.py` | `6c1edf82587bfab6` |
| `run.py` | `1b06b1b5167db0a8` |

`configs/*.yaml`, `results/*` and the contents of `outputs/*/summary.csv` and
`outputs/*/*_scores.npz` are byte-identical copies as well.

## Relation between the two working directories

The paper was produced with the original implementation plus a small revision
harness that lived in a sibling directory:

* the original directory holds `patchcore_light/` and the datasets;
* the revision directory holds **no** copy of the package. Its drivers add the
  original directory to `sys.path` and override only two modules:
  * `tools/rev_memory.py` - adds the `random_refill` and `coreset_refill`
    strategies; all other strategies delegate to `patchcore_light/memory.py`;
  * `tools/rev_metrics.py` - vectorised PRO, value-identical to
    `patchcore_light/metrics.py` (verified on synthetic and real score maps).

The 1% ablation figures therefore come from the original package plus the
harness: `outputs/g4_v_dens_refill_r001_s42` (density + hard refill, 0.941794)
and `outputs/g4_v_ours_adaptive_r001_s42` (all four modules, 0.945813), each
with 1% of the training patches (1639 of 163856) and 15 MVTec categories.

## Anonymisation

No algorithm, parameter or numerical value was modified. The only edits are:

1. the absolute path of the authors' Python interpreter replaced by
   `sys.executable` (plus one added `import sys` where needed);
2. directory constants pointing to the two development directories replaced by
   expressions that resolve to this package's root;
3. `configs_g4b_*.yaml` moved into `configs/`, with the two drivers updated;
4. absolute paths inside comments and usage examples rewritten as relative
   paths.

## Contents

* `patchcore_light/` - 10 modules, complete and runnable.
* `configs/` - 16 YAML files: PatchCore baselines, the seven ablation variants,
  the two refill variants, and the MPDD family.
* `tools/` - score-dumping runners and the two revision overrides.
* `scripts/` - experiment drivers and aggregation scripts.
* `outputs/` - 205 runs, each with `summary.csv` and per-image `*_scores.npz`
  (ablation runs also include `summary.json` with the effective configuration).
  `outputs/timing_full5_mvtec_s42/` is the five-pass re-timing of the Full bank
  used for the interquartile range in Section 5.1.
* `results/` - the aggregated tables and statistics shipped with the manuscript,
  including `results/timing_iqr.csv` (median and IQR of the per-pass retrieval
  means; five passes for the compressed banks, three for MPDD Full).
* `LICENSE` - Apache License, Version 2.0, verbatim from
  https://www.apache.org/licenses/LICENSE-2.0.txt, with the appendix placeholder
  `Copyright [yyyy] [name of copyright owner]` replaced by
  `Copyright 2026 The Authors` to keep the release anonymous.
  SHA-256: `794d65d3e9e80e3ca756692d9e8bd5d5004a212ce2f09932909f45dd67bb9be5`.

## Deliberately excluded

1. Benchmark images (MVTec AD, VisA, MPDD) - original licences apply.
2. Feature caches and logs - rebuilt automatically; several GB.
3. `g0_*` runs - they duplicate the `g1_*` artefacts for a reproduction check;
   the comparison is in `results/g0_vs_original.csv`.
4. Figure-drawing scripts that need the original images (Fig. 4); all
   quantitative panels can be rebuilt from `results/`.

## Checks performed on this package

* `scripts/g4_validate.py` reproduces `results/g4_ablation.csv` byte for byte and
  reports PASS (no two ablation variants have identical metrics).
* `scripts/g5_stats.py` reproduces `results/g5_stats.csv` and
  `results/g5_sign_test.csv` byte for byte from the released scores.
* No file contains a drive letter, a personal user directory or an e-mail address.
