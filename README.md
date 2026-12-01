# Elections, government crises and national stock markets

Advanced Data Analytics, HEC Lausanne, autumn 2026. Individual project of Alberto Migliorati.

**Question.** Do parliamentary elections and government crises move the national stock index more than an ordinary day
of the same country, do crises move it more than elections, and can facts known before the event predict which events
move it most? 23 democracies, events from 1997 to June 2023.

**Design in short.**
- Events: parliamentary elections and cabinet changes from ParlGov; each cabinet change hand-coded as a crisis, a
  planned change or ambiguous, with a trigger date and its source (`data/crises.csv`, rules in `data/coding_rules.md`).
- Abnormal returns: market model of each national index on the other 22 indices and an external factor (MSCI World),
  fitted on a window that ends 20 trading days before the event.
- Main test: the reaction of an event (largest |abnormal return| of day 0 and day +1) is ranked among the ordinary days
  of the same country within two years; the mean score of a group is compared with placebo samples of ordinary days
  (T1, T2). Prediction of the score out of sample, leaving one country out (T3). Holm correction across T1, T2, T3.

## Repository

| Path | Content |
|---|---|
| `code/01_get_data.ipynb` | Downloads ParlGov, the 23 indices and the external factor once into `data/raw/`, with hashes in `data/download_log.csv` |
| `code/02_events_features.ipynb` | Events, day 0 and day +1 on each trading calendar, eligibility, overlaps, predictors known on day 0 |
| `code/03_abnormal_returns.ipynb` | Market model, normal days, thresholds, abnormal returns and outcomes of every event |
| `code/04_event_study.ipynb` | T1 and T2 against placebo, robustness, sensitivity, secondary analyses |
| `code/05_prediction.ipynb` | Ridge regression with a penalized political block, leave-one-country-out validation, T3 |
| `code/06_reaction_types.ipynb` | Principal components and Gaussian mixture of the reaction paths against placebo, with a power study |
| `code/07_validation.ipynb` | Checks of the results: minimum detectable effects of T2 and T3, weight of each country in T1, euro-area peers, alternative trigger dates, crises close in time, election-week variance, T1 on the crises after the sample (July 2023 to October 2026), crises against planned changes, same-weekday pools |
| `code/08_figures_tables.ipynb` | Every figure and table of the paper, and the Holm correction |
| `code/helpers.py` | Paths, every setting of the analysis, data loaders |
| `code/analysis.py` | Functions used by the notebooks |
| `data/` | Hand-coded inputs: `crises.csv`, `coding_rules.md`, `robustness_sets.csv`, `trigger_recheck.csv`, `events_2023_2026.csv` and `elections_2023_2026.csv` (after the sample); `index_manifest.csv`, `download_log.csv` |
| `figures/` | Figures (PNG) and tables (CSV and LaTeX) of the paper, as produced by 08 |

`data/raw/` (licensed data) and `data/derived/` (intermediate files) are not in the repository.

**Figures and tables of the paper.** Figures 1 to 6 are `figures/figure1_*.png` to `figures/figure6_*.png`. The tables
are numbered in the order of the paper, which differs from the file names:

| Paper | File in `figures/` (`.csv` and `.tex`) |
|---|---|
| Table 1 | `table1_sample_flow` |
| Table 2 (a), (b), (c) | `table2_main_tests`, `table2b_groups_vs_placebo`, `table2c_holm_five_tests` |
| Table 3 | `table3_robustness_T1` |
| Table 4 | `table7b_key_checks` (all checks: `table7_checks`) |
| Table 5 | `table4_secondary` |
| Table 6 | `tableA3_minimum_detectable_effects` |
| Table 7 | `tableA4_country_weight` |
| Table 8 | `tableA7_crises_by_type` |
| Table 9 | `table6_associations` |
| Table 10 | `tableA8_crises_after_sample` |

The other tables (`table5_unusual_reactions`, `tableA1`, `tableA2`, `tableA5`, `tableA6`) are in `figures/` and
are not printed in the paper.

## How to run

1. Python 3.12 and the packages of `requirements.txt` (`pip install -r requirements.txt`).
2. Run the notebooks in numerical order (Restart Kernel and Run All in each), or from the project folder:
   ```
   for nb in code/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$nb" --ExecutePreprocessor.timeout=-1; done
   ```
3. Running time and resources: about 6.5 minutes for 01 to 08 on the course workspace (Nuvolos), with the raw files
   in `data/raw/`; most of it is 06 (about 4 minutes) and 05 (about 1 minute), every other notebook takes seconds.
   Nothing beyond the workspace is needed (no GPU, no credentials, no other licences). Without the raw files, 01 also
   needs internet access to download ParlGov and the Yahoo Finance series, which adds the download time.

The raw data are not distributed. 01 downloads them again into `data/raw/` and checks every file against the hashes
of our download (vintage 19 November 2026, `data/download_log.csv`). The series on Yahoo Finance are revised over
time: if a new download differs from ours, 01 stops instead of running the analysis on different data. With our raw
files in `data/raw/`, 01 checks their hashes and downloads nothing, and every result is reproduced exactly (fixed
seed in `helpers.SEED`).

## Settings

Every number of the analysis (windows, thresholds, sample sizes of the placebo and bootstrap procedures, seeds) is
in `code/helpers.py`; the notebooks import them and never redefine them.
