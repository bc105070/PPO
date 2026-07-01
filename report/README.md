# FPPO Technical Report

This directory contains an Overleaf-ready LaTeX technical report for the FPPO project.

## Files

- `main.tex`: report entry point
- `sections/`: section-level source files
- `figures/`: copied figure assets used by the report
- `scripts/`: reproducible report-only figure generation
- `tables/`: LaTeX table snippets
- `refs.bib`: bibliography
- `REPORT_REQUIREMENTS.md`: explicit writing constraints recorded for quick review

## Scope

The report targets the required technical-report structure:

- problem definition and motivation
- summary of prior work
- methodology
- numerical studies
- conclusions and limitations

The intended main-body length is 8--12 pages before the appendix.

## Local compilation

From the repository root:

```bash
python3 /Users/luozijian/.codex/plugins/cache/openai-bundled/latex/0.2.3/scripts/compile_latex.py /Users/luozijian/Desktop/fppo/report/main.tex
```

If you prefer working in Overleaf, upload the entire `report/` directory contents as a project and keep `main.tex` as the root file.

To regenerate the scorer component-ablation figure from the recorded development runs:

```bash
python3 report/scripts/generate_scorer_ablation_figure.py
```

The current claim-to-artifact mapping is recorded in
`P1_EVIDENCE_LEDGER.md`. Result validity and superseded P0 artifacts are
recorded in `../runs/P1_RESULT_VALIDITY.md`.
