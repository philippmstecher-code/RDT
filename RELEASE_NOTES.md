# Release notes

This repository holds the code that produced the paper's results. For the release, file and directory names were
standardized, comments and docstrings were edited for readability, and paths to the authors' machines were replaced
by the placeholders below. Every figure and table builder was rerun from this repository on the original data: each
figure is pixel-identical to the figure in the paper and the Supplementary Information, and each Source Data file
matches the published Source Data.

## Paths

- Per-run data: `$RDT_DATA/core` (core runs) and `$RDT_DATA/extended` (intervention and control runs), with
  `RDT_DATA` defaulting to `/data/rdt`, plus `data/experiments` inside the repository (curriculum sweep and the
  repository's own runs).
- Separate checkouts used by some launchers: `$RDT_DATA/checkouts/<name>` (this repository with `variants/<name>/`
  applied; `random_grouping` is identical to the main code).
- Launchers derive the repository root from their own location and call `$PYTHON` (default `python`); two caches are
  set by `$RDT_CACHE` and `$RDT_CACHE_DEPENDENCY`.

## Notes

- The core runs were created through the job system in `packages/backend`; `run/run_pipeline.py` runs the same
  stages from a JSON configuration.
- Launchers that call scripts not in this release say so in a comment.
- Glossary of names in the code: a *lane* is one training run, a *stove* or *job* is one stage of a run in the job
  system, and the job database (`rcx.db`) stores each run's configuration.
- A few totals in Extended Data Table 1 and the Methods (training hours, storage) were compiled from run logs; the
  per-run values are in `source_data/Source_Data_Extended_Data_Table1.xlsx`.

## Version 1.0.0

Since the first public commits (November 2026):

- Fig. 4b and Extended Data Fig. 1a draw every run as a dot (`scripts/paper/figures/fig4.py`,
  `scripts/paper/figures/extended/ed1.py`); the values are unchanged. The title of Extended Data Fig. 1a names the
  mean ("Mean false births stay below 2%").
- Fig. 2a draws the three runs behind each bar as dots, with a key in place of the words over the first pair of
  bars (`scripts/paper/figures/fig2.py`); the bars and the printed values are unchanged.
- Supplementary Fig. 3c,d draw every seed as a dot (`scripts/paper/figures/extended/supp3.py`); the values are
  unchanged.
- The 20 superclasses that CIFAR-100 defines are called "original superclasses" in the labels of Fig. 6 and Extended
  Data Figs 5 and 9 and in the names of conditions and measures in their Source Data. Dictionary keys, column names
  and file names keep `true`.
- The Source Data workbooks in `source_data/` quote the figure legends of the paper.
- `source_data/Source_Data_Supplementary_Table3.xlsx` holds the data of the paper's Supplementary Data 1 (the
  per-run correlations behind Supplementary Table 3).
- `PROVENANCE.md` gives the paper's run count (198).

## Version 1.0.1

The version archived with the paper. In `PROVENANCE.md`, the table "Numbers in the text" names the sections and
paragraphs of the paper as published. Code, derived data, figures and Source Data are those of version 1.0.0.
