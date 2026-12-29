# Replication Package

This directory contains the scripts that reproduce every table and figure of the
paper and of its supplement. Table numbers below are those of the revised
manuscript; "Supplement" refers to the supplementary material.

## Quick start

`replicate.sh` is the single entry point; every table and figure of the
manuscript maps to one of its steps (table below).

```bash
# inside a checkout of https://github.com/franciscoparrao/smelt (this folder
# is paper/replication/), or from this folder extracted on its own -- in the
# second case the tagged source is cloned automatically into ./smelt-src
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
bash replicate.sh            # all parts, about one hour
bash replicate.sh A B        # selected parts
PYTHON=.venv/bin/python bash replicate.sh D   # explicit interpreter
```

## Map from manuscript to scripts

| Manuscript element | Part / step | Command (run by replicate.sh) | Output |
|---|---|---|---|
| Table 4, learners from scikit-learn, xgboost and R in the spatial pipeline | D5 | `interop_external_learners.py` (the R row needs `Rscript` and the R package ranger) | `interop_external_learners_output.txt`, `interop_external_learners.json` |
| Table 5 and the case-study listing (Section 4.3) | D1 | `cargo run --release --example case_study_walkthrough` (the listing printed in the manuscript, verbatim) | `case_study_walkthrough_output.txt` |
| Table 6, split-conformal intervals | D4 | `conformal_intervals.py` | stdout |
| Table 7, Meuse case study (smelt-ml spatial learners against gstat) | D6 | `case_study_meuse.py` (the gstat row needs `Rscript` and the R packages sp and gstat) | `case_study_meuse_output.txt`, `case_study_meuse.json` |
| Table 8, Geographical-XGBoost against geoxgboost 1.1.1 | D2, D3 | `GXGB_ALPHA=0.5 cargo run --release --example validate_geoxgboost_blend`; `validate_geoxgboost_blend.py` | `geoxgb_validation_blend.json`, `smelt_geoxgb_test_preds_a05.csv` |
| Table 10, general-purpose learners against scikit-learn | B3, B4 | `cargo run --release --example accuracy_validation`; `accuracy_sklearn.py` | stdout |
| CatBoost-inspired engine on a 100-level categorical feature (Section 5.4) | B5, B6 | `cargo run --release --example catboost_categoricals`; `catboost_categoricals.py` | `catboost_categoricals_output.txt`, `catboost_categoricals.json` |
| Supplement Tables 1-2, training time | A1, A2, A3 | `benchmark_cpp.py`; `RAYON_NUM_THREADS=1 cargo run --release --example benchmark_large`; `compare_results.py` | `benchmark_cpp_results.json`, `benchmark_rust_results.json`, `comparison_tables.txt` |
| Supplement Figure 1, scaling | A4 | `plot_scaling.py` | `../scaling.pdf` |
| Supplement Table 3, significance tests | A5 | `statistical_analysis.py` | `statistical_analysis.txt` |
| Supplement Table 4, prediction time | B1, B2 | `cargo run --release --example benchmark_prediction`; `prediction_sklearn.py` | stdout |
| Supplement Table 5, histogram-kernel ablation | C1 | `cargo run --release --example ablation_study` | stdout |
| Extended King County comparison (not a table of the paper) | D1b | `cargo run --release --example case_study_king_county` | stdout |

Tables 1 to 3 and 9 of the paper are descriptive and have no script.

Scripts not in the table (`demo_geoxgboost.py`, `local_importance_map.py`,
`validate_geoxgboost.py`, `huasco_validation.py`, `revalidate_python.py`,
`benchmark_rust_cooled.sh`) are exploratory or auxiliary and are not needed for
any table or figure.

## Requirements

### Rust
- Rust 1.89+ (via rustup) and `git`
- smelt-ml is compiled from source: the repository two levels up, or the
  clone that `replicate.sh` makes into `./smelt-src` when run on its own

### Python
Python 3.12 and the pinned packages in `requirements.txt`
(`pip install -r requirements.txt`).

### Software versions
The numbers in the manuscript were produced with scikit-learn 1.9.1, xgboost
3.0.0, lightgbm 4.6.0, catboost 1.2.8 and geoxgboost 1.1.1; those are the pins
in `requirements.txt`. geoxgboost 1.1.1 requires scikit-learn 1.9 or later and
xgboost 3.0.0 or earlier, so one environment serves every part. Later versions
of the comparison libraries change their timings and, for scikit-learn, some
default solvers.

## Hardware

Results in the paper were obtained on:
- CPU: Intel Core i7-1270P (12th Gen, 12 cores)
- RAM: 40 GB
- Cache: L1 32K, L2 1280K, L3 18432K
- OS: Linux 6.17.0-19-generic (Ubuntu)

## Profile-Guided Optimization (PGO)

For maximum performance, build with PGO:

```bash
# 1. Install llvm-tools
rustup component add llvm-tools

# 2. Build with profiling
RUSTFLAGS="-C target-cpu=native -Cprofile-generate=/tmp/pgo-data" \
    cargo build --release --example benchmark_large

# 3. Generate profile data (run typical workloads)
./target/release/examples/benchmark_large

# 4. Merge profiles
LLVM_PROFDATA=$(find ~/.rustup -name llvm-profdata | head -1)
$LLVM_PROFDATA merge -o /tmp/pgo-data/merged.profdata /tmp/pgo-data/*.profraw

# 5. Rebuild with PGO
cargo clean
RUSTFLAGS="-C target-cpu=native -Cprofile-use=/tmp/pgo-data/merged.profdata" \
    cargo build --release --example benchmark_large
```

PGO typically provides 1.3-2.1x additional speedup over LTO alone.

## Reproducing tables and figures

See "Quick start" and the map above; `replicate.sh` prints the step label (A1, B3, ...) before each command.

| Part | What it reproduces | Scripts | Time |
|---|---|---|---|
| A | Supplement: training-time benchmarks (Tables 1-2), scaling figure (Figure 1), Wilcoxon and bootstrap significance (Table 3) | `benchmark_cpp.py`, `cargo run --example benchmark_large`, `compare_results.py`, `plot_scaling.py`, `statistical_analysis.py` | ~30 min |
| B | Supplement: prediction time (Table 4). Paper: learners against scikit-learn (Table 10), CatBoost-inspired engine on a categorical feature (Section 5.4) | `cargo run --example benchmark_prediction`, `prediction_sklearn.py`, `cargo run --example accuracy_validation`, `accuracy_sklearn.py`, `cargo run --example catboost_categoricals`, `catboost_categoricals.py` | ~5 min |
| C | Supplement: histogram-kernel ablation (Table 5) | `cargo run --example ablation_study` | ~2 min |
| D | Paper: King County case study (Table 5), Geographical-XGBoost against geoxgboost 1.1.1 (Table 8), split-conformal intervals (Table 6), interoperability (Table 4), Meuse case study (Table 7) | `cargo run --example case_study_walkthrough`, `cargo run --example validate_geoxgboost_blend` (with `GXGB_ALPHA=0.5`), `validate_geoxgboost_blend.py`, `conformal_intervals.py`, `interop_external_learners.py`, `case_study_meuse.py` | ~15 min |

The timings of the supplement that were not repeated for the revision
(prediction time, memory, profile-guided optimization, ablation) are marked
there as measured with version 1.3.0; steps B1, B2 and C1 measure them again on
the current version.

## Output files

- `benchmark_cpp_results.json`, `benchmark_rust_results.json`: raw timings (10 runs per configuration)
- `comparison_tables.txt`: Supplement Tables 1-2
- `statistical_analysis.txt`: Supplement Table 3
- `../scaling.pdf`: Supplement Figure 1
- `interop_external_learners_output.txt`, `case_study_walkthrough_output.txt`, `case_study_meuse_output.txt`: Tables 4, 5 and 7
- `geoxgb_validation_blend.json`, `smelt_geoxgb_test_preds_a05.csv`: Table 8
- Console output of the Rust examples and Python scripts for Tables 6 and 10 and Supplement Tables 4 and 5

The versions of these files shipped with the submission were produced on the
hardware listed above.

## Docker

The `Dockerfile` at the root of the repository dates from the first submission.
It installs the libraries of the timing benchmarks only (scikit-learn 1.9.1,
xgboost 3.0.0, lightgbm 4.6.0, catboost 1.2.8) and has not been updated for the
spatial parts, which also need geoxgboost and the Python bindings. The
supported route is the one of "Quick start".
