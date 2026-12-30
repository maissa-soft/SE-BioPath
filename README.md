# SE-BioPath — Joint Pan-Cancer Training, Pathology Reports and Architecture in Multimodal Survival Prediction: A Benchmark Against Block-Penalised Cox Models

Code, out-of-fold predictions and protocols for the article

> R. Sekhri, M. N. Boufenara and Z. Boufaida, \*Joint Pan-Cancer Training, Pathology Reports and Architecture in
> Multimodal Survival Prediction: A Benchmark Against Block-Penalised Cox Models\* (submitted).

SE-BioPath is the code name of the *reference network* of the article: a four-modality survival network (expression,
genomic alterations, clinical variables, pathology report) trained on 33 TCGA cancer types with a cohort-stratified
Cox likelihood, compared with pooled ridge Cox models fitted to the same patients, inputs and folds.

## Layout

```
src/            Python code (run every script from src/)
resources/      Hallmark (MSigDB) and Sanchez-Vega gene sets
final\_model/    weights of the reference network (3 seeds), featurizer and configuration
results/        out-of-fold predictions of every model (fold\*.json, <cohort>/<model>.json) and report/\*.csv
docs/protocols/ protocols fixed before the corresponding computations (see below)
docs/CHANGELOG\_fr.md  revision notes (French)
data/           created by the download scripts (not versioned)
```

## Installation

```
pip install -r requirements.txt
```

CPU only (Python 3.11 or later). About 3.5 GB of memory per training job.

## Data

* `python src/download\_tcga.py --all --legacy` downloads the 32 TCGA PanCanAtlas 2018 studies from the cBioPortal
datahub (pinned commit `86690e1`) and the legacy clinical tables (FIGO stage, receptor status).
* Pathology reports: download `TCGA\_Reports.csv` (TCGA-Reports, Kefeli \& Tatonetti 2024, Mendeley Data,
DOI 10.17632/hyg5xkznpx.1) into `data/reports/`.
* `python src/prepare\_data.py <STUDY> ...` (from the repository root) writes `data/processed/<STUDY>.pkl`.
A patient is eligible if it has valid OS, RNA-seq, copy number and a record in the PanCanAtlas mutation file.
* METABRIC: `python src/prepare\_external.py`.

## Main analyses

|Article|Script(s)|
|-|-|
|Reference network (main split, other seeds, site-grouped folds)|`txt33.py --variants T3 T0 \[--fold-seed S] \[--site]`|
|Pooled ridge Cox models and modality sets|`pooled\_baselines.py`, `review2\_linear.py modalities`|
|Joint training vs one model per cohort (ridge), one penalty|`bench\_linear.py --models pooled12\_norep percohort\_norep ... \[--fold-seed S] \[--site]`, `rev30\_bench.sh`, `rev30\_joint\_stats.py`|
|Same with a separate clinical penalty (block penalty), no report|`rev38\_blk.sh`, `rev38\_blk\_stats.py`; expression effect: `rev39\_expr\_stats.py`|
|Same with the report (one penalty; report sharing the clinical factor)|`rev40\_rep.sh`, `rev40\_rep\_stats.py`|
|Same with three penalties (clinical, R1, R2), interaction report x joint training|`rev42\_b3x.sh`, `rev42\_b3x\_stats.py` (clinical factor 1, 0.1, 0.01; `rev41\_b3.sh`, `rev41\_b3\_stats.py`: earlier grid stopping at 0.1)|
|Per-cohort baselines (CoxNet, clinical Cox)|`percohort\_baselines\_wide.py`, `rev29\_fallback.py`, `assemble\_baselines\_wide.py`|
|Published architectures (MultiSurv, Cox-PASNet, SNN)|`pooled\_published.py`, `published\_eval.py`, `published\_seeds\_stats.py`|
|Input rule|`rule\_select.py`, `rule\_seeds.py`|
|Statistics (hierarchical bootstrap, corrected resampled t-test, Holm)|`review\_stats.py`, `repcv\_stats.py`, `review2\_primary.py`|
|Calibration and METABRIC|`review2\_calibration.py`, `metabric\_noalt.py`, `ext12\_metabric.py`|
|Checks (R1 rules, BLCA/LUAD)|`r1\_validation.py`, `blca\_luad\_check2.py`|
|Every number of the article|`results\_registry.py build \&\& results\_registry.py render`, `numbers\_rev20.py`, `check\_numbers.py`|

## Protocols

`docs/protocols/` holds the protocols written before the corresponding computations (file names start with the date
they were fixed): the 12-cohort extension and its hypotheses, pre-training on 33 types, the pathology-report study and
the confirmatory test on the outer-fold seed 31 (enriched clinical block, not confirmed). Three exploratory studies
on a separate rebuild of the data (concept tokens, slide embeddings, site-invariant fusion) have protocols here but
are not part of the benchmark reported in the article. They were kept as internal
files during the study; this repository and its Zenodo archive are their first public record.

## Paths

Scripts are run from `src/` and use relative paths. Optional locations can be set with environment variables:
`REPORTS\_CSV` (pathology reports), `ARTICLE\_DIR` (LaTeX output of `results\_registry.py`, default `../article`),
`EXT\_CODE` (external code of the published architectures), `PUBMEDBERT\_DIR` (PubMedBERT weights).

## Licence

MIT (see `LICENSE`). TCGA, TCGA-Reports and METABRIC data are subject to their own terms.

