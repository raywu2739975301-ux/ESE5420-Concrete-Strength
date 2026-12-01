"""Concrete strength baseline checkpoint. No held-out test scores are computed.

Run: python run_baseline.py
Requires Python 3.12 and the packages in requirements.txt.
The source workbook is cached in data/; all derived files go to results/.
"""

from pathlib import Path
import hashlib
import io
import json
import platform
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import scipy
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_FOLDS = 5
ALPHAS = np.logspace(-4, 4, 9)
DATA_URL = "https://archive.ics.uci.edu/static/public/165/concrete%2Bcompressive%2Bstrength.zip"
SOURCE_SHA256 = "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
COLUMNS = ["cement", "slag", "fly_ash", "water", "superplasticizer",
           "coarse_aggregate", "fine_aggregate", "age_days", "strength_mpa"]


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def run():
    data_dir, out = BASE / "data", BASE / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    workbook = data_dir / "Concrete_Data.xls"
    if not workbook.exists():
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        workbook.write_bytes(archive.read("Concrete_Data.xls"))
        (data_dir / "Concrete_Readme.txt").write_bytes(archive.read("Concrete_Readme.txt"))
    checksum = hashlib.sha256(workbook.read_bytes()).hexdigest()
    if checksum != SOURCE_SHA256:
        raise ValueError("Source workbook changed. Check the data before rerunning.")
    raw = pd.read_excel(workbook, engine="xlrd")
    assert raw.shape == (1030, 9)
    raw.columns = COLUMNS
    assert raw.isna().sum().sum() == 0
    assert np.isfinite(raw.to_numpy(dtype=float)).all()
    duplicate_mask = raw.duplicated(keep="first")
    # Drop exact copies only; distinct responses with identical inputs are retained.
    data = raw.loc[~duplicate_mask].copy()
    source_rows = data.index.to_numpy() + 1  # one-based data row, excluding header
    data.reset_index(drop=True, inplace=True)
    # A mixture is its seven ingredient amounts. Age and target are excluded.
    group_index = pd.MultiIndex.from_frame(data[COLUMNS[:7]])
    groups, _ = pd.factorize(group_index, sort=True)
    X = data[COLUMNS[:8]].to_numpy(dtype=float)
    y = data["strength_mpa"].to_numpy(dtype=float)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    dev_idx, test_idx = next(splitter.split(X, groups=groups))
    assert set(groups[dev_idx]).isdisjoint(set(groups[test_idx]))
    # No model sees the held-out targets and no test predictions are made.
    X_dev, y_dev, g_dev = X[dev_idx], y[dev_idx], groups[dev_idx]
    outer_cv = GroupKFold(n_splits=N_FOLDS)
    folds = list(outer_cv.split(X_dev, y_dev, groups=g_dev))

    manifest = pd.DataFrame({"source_row": source_rows, "mixture_id": groups,
                             "split": "test", "cv_fold": 0})
    manifest.loc[dev_idx, "split"] = "development"
    linear = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())])
    ridge = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
    models = {"Training mean": DummyRegressor(strategy="mean"),
              "Linear regression": linear}
    records, predictions, tuning = [], [], []
    for fold_id, (train, valid) in enumerate(folds, start=1):
        train_groups, valid_groups = set(g_dev[train]), set(g_dev[valid])
        assert train_groups.isdisjoint(valid_groups)
        assert (train_groups | valid_groups).isdisjoint(set(groups[test_idx]))
        manifest.loc[dev_idx[valid], "cv_fold"] = fold_id
        for name, estimator in models.items():
            fitted = clone(estimator).fit(X_dev[train], y_dev[train])
            pred = fitted.predict(X_dev[valid])
            records.append({"fold": fold_id, "model": name,
                            "train_n": len(train), "valid_n": len(valid),
                            "train_groups": len(train_groups), "valid_groups": len(valid_groups),
                            "train_rmse_mpa": rmse(y_dev[train], fitted.predict(X_dev[train])),
                            "cv_rmse_mpa": rmse(y_dev[valid], pred)})
            predictions.extend({"source_row": int(source_rows[dev_idx[row]]),
                                "mixture_id": int(g_dev[row]), "fold": fold_id,
                                "model": name, "actual_mpa": float(y_dev[row]),
                                "predicted_mpa": float(value)}
                               for row, value in zip(valid, pred))
        # Supplementary tuned course baseline. Inner folds select alpha; the outer
        # fold scores it. This avoids reporting tuning CV as unbiased performance.
        search = GridSearchCV(ridge, {"model__alpha": ALPHAS},
                              scoring="neg_mean_squared_error",
                              cv=GroupKFold(n_splits=N_FOLDS), n_jobs=1)
        search.fit(X_dev[train], y_dev[train], groups=g_dev[train])
        pred = search.predict(X_dev[valid])
        records.append({"fold": fold_id, "model": "Ridge (nested CV)",
                        "train_n": len(train), "valid_n": len(valid),
                        "train_groups": len(train_groups), "valid_groups": len(valid_groups),
                        "train_rmse_mpa": rmse(y_dev[train], search.predict(X_dev[train])),
                        "cv_rmse_mpa": rmse(y_dev[valid], pred)})
        predictions.extend({"source_row": int(source_rows[dev_idx[row]]),
                            "mixture_id": int(g_dev[row]), "fold": fold_id,
                            "model": "Ridge (nested CV)", "actual_mpa": float(y_dev[row]),
                            "predicted_mpa": float(value)}
                           for row, value in zip(valid, pred))
        tuning.append({"outer_fold": fold_id, "alpha": float(search.best_params_["model__alpha"])})
        print(f"Finished grouped fold {fold_id}/5", flush=True)

    # Final alpha chosen on all development data. Not a held-out performance score.
    final_search = GridSearchCV(ridge, {"model__alpha": ALPHAS},
                                scoring="neg_mean_squared_error", cv=folds, n_jobs=1)
    final_search.fit(X_dev, y_dev)
    scores = pd.DataFrame(records)
    oof = pd.DataFrame(predictions)
    summary = []
    for name in list(models) + ["Ridge (nested CV)"]:
        values = scores.loc[scores.model == name, "cv_rmse_mpa"].to_numpy()
        rows = oof.loc[oof.model == name]
        summary.append({"model": name, "mean_cv_rmse_mpa": float(values.mean()),
                        "fold_sd_mpa": float(values.std(ddof=1)),
                        "fold_se_mpa": float(values.std(ddof=1) / np.sqrt(N_FOLDS)),
                        "pooled_oof_rmse_mpa": rmse(rows.actual_mpa, rows.predicted_mpa)})
    summary_frame = pd.DataFrame(summary)
    scores.to_csv(out / "fold_scores.csv", index=False)
    summary_frame.to_csv(out / "cv_summary.csv", index=False)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    manifest.to_csv(out / "split_manifest.csv", index=False)
    grid = pd.DataFrame({"alpha": final_search.cv_results_["param_model__alpha"],
                         "mean_cv_mse": -final_search.cv_results_["mean_test_score"],
                         "rank": final_search.cv_results_["rank_test_score"]})
    grid.to_csv(out / "ridge_tuning.csv", index=False)
    age_counts = data.groupby(COLUMNS[:7], sort=True)["age_days"].nunique()
    metrics = {
        "data_source": "Yeh (1998), UCI Concrete Compressive Strength, DOI: 10.24432/C5PK67",
        "source_sha256": checksum,
        "raw_rows": len(raw), "exact_duplicate_rows_removed": int(duplicate_mask.sum()),
        "clean_rows": len(data), "n_features": 8, "missing_values": 0,
        "mixture_groups": len(set(groups)),
        "mixtures_with_multiple_ages": int((age_counts > 1).sum()),
        "same_inputs_different_target_extra_rows": int(data.duplicated(COLUMNS[:8]).sum()),
        "development_rows": len(dev_idx), "test_rows": len(test_idx),
        "development_groups": len(set(g_dev)), "test_groups": len(set(groups[test_idx])),
        "split_seed": SEED, "test_group_fraction_requested": 0.2,
        "cv": "GroupKFold(5), deterministic, no shuffle; grouping by seven ingredient amounts",
        "alpha_grid": ALPHAS.tolist(),
        "development_selected_ridge_alpha": float(final_search.best_params_["model__alpha"]),
        "nested_ridge_selected_alphas": tuning,
        "test_evaluated": False,
        "summary": summary,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_figure(scores, summary_frame, metrics, out / "baseline.png")
    print("\n" + summary_frame.to_string(index=False))
    print("\nData audit:", json.dumps({k: v for k, v in metrics.items()
                                          if k not in ["summary", "versions", "nested_ridge_selected_alphas"]}, indent=2))
    print("\nHeld-out test set was NOT evaluated.")
    return metrics


def make_figure(scores, summary, audit, filename):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#8c9aa9", "#146d86", "#ba6c37"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.6), gridspec_kw={"width_ratios": [1, 1.2]})
    names = summary.model.tolist()
    labels = ["Training\nmean", "Linear\nregression", "Ridge\n(nested CV)"]
    for i, (name, color) in enumerate(zip(names, colors)):
        values = scores.loc[scores.model == name].sort_values("fold").cv_rmse_mpa.to_numpy()
        mean = float(summary.iloc[i].mean_cv_rmse_mpa)
        sd = float(summary.iloc[i].fold_sd_mpa)
        ax1.errorbar(i, mean, yerr=sd, fmt="o", color=color, capsize=6,
                     markersize=8, elinewidth=2, zorder=3)
        ax1.scatter(i + np.linspace(-0.1, 0.1, 5), values, color=color,
                    alpha=0.45, s=24, zorder=2)
        ax1.annotate(f"{mean:.2f}", (i, mean + sd), xytext=(0, 9),
                     textcoords="offset points", ha="center", color=color, weight="bold")
        ax2.plot(range(1, 6), values, marker="o", linewidth=1.8,
                 label=name, color=color)
    ax1.set_xticks(range(3), labels)
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylim(0, max(summary.mean_cv_rmse_mpa + summary.fold_sd_mpa) + 4)
    ax1.set_ylabel("RMSE (MPa); lower is better")
    ax1.set_title("Mean CV RMSE with fold spread", loc="left", weight="bold", pad=14)
    ax2.set_title("The same five held-out mixture folds", loc="left", weight="bold", pad=14)
    ax2.set_xlabel("Outer validation fold")
    ax2.set_ylabel("Fold RMSE (MPa)")
    ax2.set_xticks(range(1, 6))
    ax2.legend(frameon=False, loc="best", fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color="#e5e9ed", linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Concrete strength prediction | baseline checkpoint", x=0.075,
                 ha="left", y=0.975, fontsize=16, weight="bold", color="#173444")
    fig.text(0.075, 0.9,
             f"Development: {audit['development_rows']} rows / {audit['development_groups']} mixtures"
             f"    |    Reserved test: {audit['test_rows']} rows / {audit['test_groups']} mixtures (not evaluated)",
             fontsize=10, color="#53616e")
    fig.text(0.075, 0.07,
             "Dots: individual fold scores. Error bars: +/- 1 sample SD across five folds; not a confidence interval.\n"
             "Mixture = seven ingredient amounts (age excluded). Scaling is fitted inside every fold. Ridge uses grouped inner CV.",
             fontsize=8.8, color="#53616e", linespacing=1.6)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.79, bottom=0.22, wspace=0.3)
    fig.savefig(filename, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    run()
