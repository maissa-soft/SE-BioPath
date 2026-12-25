# SE-BioPath — Joint Pan-Cancer Training, Pathology Reports and Architecture in Multimodal Survival Prediction: A Benchmark Against Block-Penalised Cox Models

Code, out-of-fold predictions and protocols for the article

> R. Sekhri, M. N. Boufenara and Z. Boufaida, *Joint Pan-Cancer Training, Pathology Reports and Architecture in
> Multimodal Survival Prediction: A Benchmark Against Block-Penalised Cox Models* (submitted).

SE-BioPath is the code name of the *reference network* of the article: a four-modality survival network (expression,
genomic alterations, clinical variables, pathology report) trained on 33 TCGA cancer types with a cohort-stratified
Cox likelihood, compared with pooled ridge Cox models fitted to the same patients, inputs and folds.

## Layout

```
src/            Python code (run every script from src/)
resources/      Hallmark (MSigDB) and Sanchez-Vega gene sets
final_model/    weights of the reference network (3 seeds), featurizer and configuration
results/        out-of-fold predictions of every model (fold*.json, <cohort>/<model>.json) and report/*.csv
docs/protocols/ protocols fixed before the corresponding computations (see below)
docs/CHANGELOG_fr.md  revision notes (French)
data/           created by the download scripts (not versioned)
```

## Installation

```
pip install -r requirements.txt
```

CPU only (Python 3.11 or later). About 3.5 GB of memory per training job.

## Data

* `python src/download_tcga.py --all --legacy` downloads the 32 TCGA PanCanAtlas 2018 studies from the cBioPortal
  datahub (pinned commit `86690e1`) and the legacy clinical tables (FIGO stage, receptor status).
* Pathology reports: download `TCGA_Reports.csv` (TCGA-Reports, Kefeli & Tatonetti 2024, Mendeley Data,
  DOI 10.17632/hyg5xkznpx.1) into `data/reports/`.
* `python src/prepare_data.py <STUDY> ...` (from the repository root) writes `data/processed/<STUDY>.pkl`.
  A patient is eligible if it has valid OS, RNA-seq, copy number and a record in the PanCanAtlas mutation file.
* METABRIC: `python src/prepare_external.py`.

## Main analyses

| Article | Script(s) |
|---|---|
| Reference network (main split, other seeds, site-grouped folds) | `txt33.py --variants T3 T0 [--fold-seed S] [--site]` |
| Pooled ridge Cox models and modality sets | `pooled_baselines.py`, `review2_linear.py modalities` |
| Joint training vs one model per cohort (ridge), one penalty | `bench_linear.py --models pooled12_norep percohort_norep ... [--fold-seed S] [--site]`, `rev30_bench.sh`, `rev30_joint_stats.py` |
| Same with a separate clinical penalty (block penalty), no report | `rev38_blk.sh`, `rev38_blk_stats.py`; expression effect: `rev39_expr_stats.py` |
| Same with the report (one penalty; report sharing the clinical factor) | `rev40_rep.sh`, `rev40_rep_stats.py` |
| Same with three penalties (clinical, R1, R2), interaction report x joint training | `rev42_b3x.sh`, `rev42_b3x_stats.py` (clinical factor 1, 0.1, 0.01; `rev41_b3.sh`, `rev41_b3_stats.py`: earlier grid stopping at 0.1) |
| Per-cohort baselines (CoxNet, clinical Cox) | `percohort_baselines_wide.py`, `rev29_fallback.py`, `assemble_baselines_wide.py` |
| Published architectures (MultiSurv, Cox-PASNet, SNN) | `pooled_published.py`, `published_eval.py`, `published_seeds_stats.py` |
| Input rule | `rule_select.py`, `rule_seeds.py` |
| Statistics (hierarchical bootstrap, corrected resampled t-test, Holm) | `review_stats.py`, `repcv_stats.py`, `review2_primary.py` |
| Calibration and METABRIC | `review2_calibration.py`, `metabric_noalt.py`, `ext12_metabric.py` |
| Checks (R1 rules, BLCA/LUAD) | `r1_validation.py`, `blca_luad_check2.py` |
| Every number of the article | `results_registry.py build && results_registry.py render`, `numbers_rev20.py`, `check_numbers.py` |

## Protocols

`docs/protocols/` holds the protocols written before the corresponding computations (file names start with the date
they were fixed): the 12-cohort extension and its hypotheses, pre-training on 33 types, the pathology-report study and
the confirmatory test on the outer-fold seed 31 (enriched clinical block, not confirmed). Three exploratory studies
on a separate rebuild of the data (concept tokens, slide embeddings, site-invariant fusion) have protocols here but
are not part of the benchmark reported in the article. They were kept as internal
files during the study; this repository and its Zenodo archive are their first public record.

## Paths

Scripts are run from `src/` and use relative paths. Optional locations can be set with environment variables:
`REPORTS_CSV` (pathology reports), `ARTICLE_DIR` (LaTeX output of `results_registry.py`, default `../article`),
`EXT_CODE` (external code of the published architectures), `PUBMEDBERT_DIR` (PubMedBERT weights).

## Use of AI tools

Code, analyses and text revisions were prepared with the assistance of an AI model (Claude, Anthropic) under the
authors' direction; the authors checked the results and take responsibility for them (see the article's declarations).

## Licence

MIT (see `LICENSE`). TCGA, TCGA-Reports and METABRIC data are subject to their own terms.
