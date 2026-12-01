# Analysis Complete revision

Submit `draft.pdf` for the November 30 Analysis Complete checkpoint. Canvas
requires one updated NeurIPS-style PDF per group. Kuanrong Li uploads it because
Li comes first alphabetically among Li, Liu and Wu. This ZIP is the supporting
source and reproducibility package, not an additional Canvas upload requirement.

## Paper

- Preserved NeurIPS formatting and typeset ingredient units as kg/m^3 without
  the empty equation boxes present in the separate Word export.
- Used full author names: Yujun Liu, Kuanrong Li and Yuanrui Wu.
- Added the supplied public code repository to `paper_metadata.json` and the
  paper as a clickable HTTPS link. The repository was checked for anonymous
  read access and contains the analysis scripts, data and saved results.
- Retained a consistent AI use statement covering code generation, experiment
  execution/debugging, literature lookup, numerical checks, figures and drafting.
- Kept all estimates, intervals, model settings and substantive conclusions.

## Code and immutable records

- `verify.py` now interprets archived Windows path keys on Windows, macOS and
  Linux. It also checks every saved bootstrap draw for development, test and
  the stricter-component sensitivity analysis.
- `analyze_portable.py test` validates and reuses the saved completed test pass.
  It cannot start a new test evaluation.
- The original hashed `analyze.py`, protocol, timestamps, data, predictions,
  numerical result files and historical experiment scripts are unchanged.
  `PRESERVED_ARTIFACTS_SHA256.json` records their original hashes.
- The paper renderer verifies any existing error-concentration table instead
  of overwriting it. It reads saved results and does not fit models.

## Local checks

```text
python -m pip install -r requirements.txt
python verify.py
python analyze_portable.py test
python render_paper.py
pdflatex -interaction=nonstopmode -halt-on-error draft.tex
pdflatex -interaction=nonstopmode -halt-on-error draft.tex
```

The public repository still contains the teammate's earlier package until the
group uploads this revised package. No remote repository changes were made.
