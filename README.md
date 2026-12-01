# LLW — Concrete Strength for Unseen Mixtures

Analysis Complete checkpoint, November 30, 2026. Members: Yujun Liu, Kuanrong Li, Yuanrui Wu.

`draft.pdf` is the revised Analysis Complete submission in NeurIPS style. It has five main-text pages plus one acknowledgement/reference page. The November 30 Canvas assignment accepts one PDF per group; Kuanrong Li uploads it because Li comes first alphabetically among Li, Liu and Wu. The writing may still be rough, but final experiments, paired error bars, main figures/tables and limitations must be present. This ZIP is the supporting reproducibility package, not a separate required upload for that checkpoint.

Code repository: https://github.com/raywu2739975301-ux/ESE5420-Concrete-Strength . Anonymous read access and the presence of source/data/results were checked. The supplied URL is included in `paper_metadata.json` and as a clickable link in the paper. The group can upload this revised package to update the existing repository; no remote changes were made during this revision.

Quick checks on Windows, macOS or Linux:

```text
python -m pip install -r requirements.txt
python verify.py
python analyze_portable.py test
```

These commands validate saved results without fitting models. `analyze.py` remains the original frozen script, byte-for-byte. Its archived Windows path keys are handled by the new portable entry point. Do not edit its protocol, timestamps or saved predictions. See `REVISION_NOTES.md` for the changes.

## Main conclusions

| Frozen test model | RMSE (MPa) | Difference from OLS | Paired 95% mixture-bootstrap interval |
|---|---:|---:|---:|
| Training mean | 16.158086 | +6.573239 | [4.528603, 8.781725] |
| OLS | 9.584847 | 0 | reference |
| Degree-3 ridge, alpha=1 | 8.463517 | -1.121330 | [-4.109324, 1.886691] |
| Standardized kNN, k=2 | 7.206206 | -2.378640 | [-3.739475, -0.989608] |

Negative differences favor the model. Polynomial regression is better on development OOF predictions, but its final-test improvement is uncertain. kNN's test difference excludes zero. Both are conditional comparisons for the saved predictions; there is no unconditional claim about algorithm superiority.

## Data, splits, and original model selection

Source: Yeh, I. (1998), *Concrete Compressive Strength* [Dataset], UCI Machine Learning Repository, https://doi.org/10.24432/C5PK67. Dataset page: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/. The workbook and original UCI readme are included unchanged; cleaning removes 25 exact duplicate rows, retaining 1,005 observations.

The seven ingredient amounts define recipe IDs; age is a predictor but is excluded from the key. The original seed-42 group assignment is unchanged. Development: 342 recipes / 810 rows; test: 86 recipes / 195 rows. Every development outer fold has 162 observations. Inner grouped 5-fold CV selects polynomial degree 1-3 and ridge alpha=10**j (j=-4,...,4), or kNN k=1,...,50. All model scaling is fitted inside the relevant fold. The November 16 full-development choices, degree three / alpha=1 and k=2, were retained for the test.

The model fit is `PolynomialFeatures(include_bias=False) -> StandardScaler -> Ridge`, with an unpenalized intercept. kNN is `StandardScaler -> uniform-weight KNeighborsRegressor`, Euclidean distance, brute-force queries. OLS has an intercept and eight predictors; its standardizer preserves the unpenalized linear function class.

## Environment

Use Python 3.12 and `python -m pip install -r requirements.txt`. Exact installed versions and hashes are recorded in `protocol.json`. Original historical scripts and their inputs are provided in `history/` so that the cached OOF predictions can be traced to their training and tuning code.

## Analysis stages

The original analysis executed these stages sequentially:

```text
python analyze.py development
python analyze.py freeze
python analyze.py test
```

1. `development` audits recipe proximity, computes the degree-three penalty curve, resamples the stored nested OOF predictions, and fits a development-only stricter-group sensitivity experiment. It does not extract test inputs or responses for modeling.
2. `freeze` writes an exclusive `protocol.json`, including the fixed model settings, input/code hashes, metric, bootstrap definitions, and seeds. It preserves an existing freeze record.
3. `test` validates the frozen hashes, fits the fixed models on development, creates a started-pass record, then makes the original single test prediction pass and saves its output. Subsequent invocations reuse that saved file without a new fit or test prediction. A previously started but incomplete pass cannot silently restart.

The delivered package already contains the freeze and completion records. Do not remove those records or overwrite the frozen artifacts. You can inspect them and run `python verify.py`; `python analyze_portable.py test` validates/reuses the delivered predictions on Windows, macOS and Linux. The original `python analyze.py test` command uses Windows-formatted archived hash paths and is retained only as the frozen historical entry point. The immutable historical records document the original evaluation; a future independent reproduction is distinct from tuning on the held-out set.

## Paired uncertainty

Each of 5,000 bootstrap replicates samples whole mixture IDs with replacement, includes every age with the sampled group multiplicity, and uses identical sampled groups for every model. Within each draw, compute row-weighted RMSE for the model and OLS, then subtract. Intervals are the 2.5th/97.5th percentiles. Development seed: 5420001; test seed: 5420002. Draws and bootstrap RMSEs are saved in NPZ files.

For the stricter-group sensitivity, the resampling unit is a connected ingredient-neighborhood component, not the original exact recipe ID; seed: 5420101. All intervals condition on the fitted/predicted values. Development OOF bootstrap does not estimate the full uncertainty from refitting, CV overlap, or analyst model selection. Test bootstrap conditions on the trained models and approximates sampling variability over the recorded mixtures.

The main paired statistic uses pooled OOF RMSE. It differs from the previous arithmetic mean fold RMSE (OLS 10.706, polynomial 7.218, kNN 9.424). The current pooled development values are 10.708067, 7.227625, and 9.611098, respectively. This change is a transparent aggregation distinction, not a change in predictions.

## Near recipes and the flexibility question

Every development validation row is compared with outer-training recipes in the seven ingredients, excluding age and target, after fitting ingredient standard deviations on the training portion. Counts at standardized Euclidean distance <=0.001, <=0.01, <=0.05, and <=0.1 are 0, 8, 124, and 172 out of 810. Strict near-zero neighbors are uncommon, while broader overlap remains substantial. Small k alone is not evidence of duplicate leakage, and the audit does not prove its causal explanation.

The sensitivity groups development recipes by connected components of pairs differing by <=1 kg/m^3 in every ingredient. This yields 268 components from 342 recipe IDs; no test assignment is changed. Five-fold component CV uses fixed OLS, degree-three/alpha=1, and kNN k=2 specifications. Its new partition and fixed fitting rules differ from the primary nested procedures; score differences are not isolated causal effects of rounding.

The degree-three alpha diagnostic uses 17 logarithmic penalties from 10^-8 to 10^8. Validation error rises with sufficiently weak regularization even as training error decreases. This answers the requested flexibility question through a penalty curve; degree four was not tested, and the optimal degree outside 1-3 is still unknown. The expanded diagnostic grid did not alter test settings.

## Files

- `analyze.py`: development analysis, exclusive protocol freeze, and the original one-time test workflow.
- `verify.py`: portable checks of all original preserved hashes, predictions, all 5,000 saved resamples per experiment, percentile endpoints, literal whole-group replication, split consistency and freeze chronology. It does not refit models.
- `analyze_portable.py`: validates/reuses only the completed saved test pass with compatible path handling; it cannot create a new evaluation.
- `PRESERVED_ARTIFACTS_SHA256.json`: original hashes of data, numerical results, frozen analysis code and protocol records.
- `REVISION_NOTES.md`: changes and submission guidance.
- `render_paper.py`: creates standalone LaTeX and figures from saved frozen predictions only. The real repository URL is already in `paper_metadata.json`; rendering does not rerun experiments.
- `draft.tex`: standalone source with the official NeurIPS style embedded unchanged. Compile twice with a modern LaTeX distribution, or upload it to Overleaf. Figures are inline vector plots.
- `protocol.json`, `test_evaluation_started.json`, `test_evaluation_completed.json`: original protocol and evaluation audit trail.
- `data/`: original workbook, split manifest, original OOF caches, and earlier tuning-curve inputs.
- `results/`: saved development/test predictions, paired interval tables and resamples, near-neighbor diagnostics, component sensitivity predictions, penalty curves, figures, and test-error concentration.
- `history/`: baseline and early-draft source programs and their input data. Their outputs can be regenerated in those subdirectories without overwriting the current frozen predictions.

## Course-paper disclosures

The paper includes an AI use statement identifying OpenAI Codex's roles in code generation, execution, checks, literature lookup, figures, and drafting. It does not claim that human authors personally executed or reviewed work when that has not been confirmed. Project responsibility assignments follow the original proposal and should be confirmed by the group before final submission. Literature claims cite the public UCI source, Roberts et al. (2017), Bengio and Grandvalet (2004), and Pedregosa et al. (2011).

The code URL points to the supplied public group repository. The December 4 Paper and Video Draft is a separate checkpoint. Its detailed video and final-paper requirements should be checked against their Canvas pages.
