"""Train, evaluate and explain churn models.

Usage:  python train.py [--data data/European_Bank.csv]

Outputs
  models/models.joblib     all fitted pipelines + chosen best model name
  models/metadata.json     metrics, threshold, importances, EDA tables
  models/test_scores.csv   test-set probabilities (for the dashboard)
  reports/figures/*.png    figures used in the research paper
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from churn.features import (RAW_FEATURES, TARGET, add_features, clean, feature_names, load_raw,
                            make_preprocessor)

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).parent
MODELS = ROOT / "models"
FIGS = ROOT / "reports" / "figures"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
CHURN_C, STAY_C = "#c2410c", "#2563eb"


def model_zoo() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                max_features="sqrt", n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                                        max_depth=3, subsample=0.8, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                                 eval_metric="logloss", random_state=SEED, n_jobs=-1),
    }


def scores(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "roc_auc": roc_auc_score(y, p)}


def eda(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["AgeBand"] = pd.cut(d["Age"], [17, 29, 39, 49, 59, 100], labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    d["BalanceBand"] = np.where(d["Balance"] == 0, "Zero", pd.qcut(d["Balance"].where(d["Balance"] > 0), 3,
                                labels=["Low", "Mid", "High"]).astype(str))
    d["TenureBand"] = pd.cut(d["Tenure"], [-1, 2, 5, 8, 10], labels=["0-2", "3-5", "6-8", "9-10"])
    d["Engagement"] = d["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    out = {"n_rows": len(d), "churn_rate": d[TARGET].mean(), "missing": int(df.isna().sum().sum())}
    for col in ["Geography", "Gender", "NumOfProducts", "IsActiveMember", "HasCrCard", "AgeBand",
                "BalanceBand", "TenureBand"]:
        g = d.groupby(col, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
        g[col] = g[col].astype(str)
        out[f"by_{col}"] = [{"group": str(r[col]), "churn_rate": r["mean"], "n": int(r["size"])}
                            for _, r in g.iterrows()]
    ct = d.pivot_table(index="NumOfProducts", columns="Engagement", values=TARGET, aggfunc="mean")
    out["products_x_engagement"] = {str(i): {c: (None if pd.isna(v) else v) for c, v in row.items()}
                                    for i, row in ct.iterrows()}
    num = d[["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary", TARGET]]
    out["means_by_class"] = num.groupby(TARGET).mean().T.to_dict()
    return out


def eda_figures(df: pd.DataFrame) -> None:
    d = df.copy()
    d["AgeBand"] = pd.cut(d["Age"], [17, 29, 39, 49, 59, 100], labels=["18-29", "30-39", "40-49", "50-59", "60+"])
    d["Engagement"] = d["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col, title in zip(axes.flat,
                              ["NumOfProducts", "Engagement", "AgeBand", "Geography", "Gender", "Tenure"],
                              ["Products held", "Engagement status", "Age band", "Geography", "Gender",
                               "Tenure (years)"]):
        r = d.groupby(col, observed=True)[TARGET].mean() * 100
        ax.bar(r.index.astype(str), r.values, color=CHURN_C, alpha=0.85)
        ax.axhline(d[TARGET].mean() * 100, ls="--", c="grey", lw=1)
        ax.set_title(f"Churn rate by {title.lower()}")
        ax.set_ylabel("% churned")
        for i, v in enumerate(r.values):
            ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "eda_churn_rates.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col in zip(axes, ["Age", "Balance", "CreditScore"]):
        for v, c, lab in [(0, STAY_C, "Retained"), (1, CHURN_C, "Churned")]:
            ax.hist(d.loc[d[TARGET] == v, col], bins=35, alpha=0.55, color=c, label=lab, density=True)
        ax.set_title(f"{col} distribution")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "eda_distributions.png")
    plt.close(fig)

    ct = d.pivot_table(index="NumOfProducts", columns="Engagement", values=TARGET, aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ct.plot(kind="bar", ax=ax, color=["#1d4ed8", CHURN_C], rot=0)
    ax.set_title("Churn by products held and engagement")
    ax.set_ylabel("% churned")
    fig.tight_layout()
    fig.savefig(FIGS / "eda_products_engagement.png")
    plt.close(fig)


def main(data_path: str) -> None:
    MODELS.mkdir(exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    df = clean(load_raw(data_path))
    print(f"Loaded {len(df)} rows; churn rate {df[TARGET].mean():.3f}")
    eda_stats = eda(df)
    eda_figures(df)

    X, y = df[RAW_FEATURES].copy(), df[TARGET].astype(int)
    num_cols = [c for c in RAW_FEATURES if c not in ("Geography", "Gender")]
    X[num_cols] = X[num_cols].astype(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train churn {y_tr.mean():.3f} | Test churn {y_te.mean():.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fitted, results, test_probs = {}, {}, {}
    for name, est in model_zoo().items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
        cvr = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=["roc_auc", "f1", "recall", "precision"], n_jobs=1)
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        fitted[name], test_probs[name] = pipe, p
        results[name] = {"cv": {k.replace("test_", ""): float(np.mean(v)) for k, v in cvr.items()
                                if k.startswith("test_")},
                         "cv_auc_std": float(np.std(cvr["test_roc_auc"])),
                         "test@0.5": scores(y_te, p)}
        print(f"{name:20s} CV AUC {results[name]['cv']['roc_auc']:.4f}  test AUC {results[name]['test@0.5']['roc_auc']:.4f}")

    best = max(results, key=lambda n: results[n]["cv"]["roc_auc"])
    print("Best model by CV ROC-AUC:", best)

    # Threshold chosen on out-of-fold training predictions (no test leakage) to maximise F1.
    oof = cross_val_predict(clone(fitted[best]), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    pr, rc, th = precision_recall_curve(y_tr, oof)
    f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    thr = float(th[np.argmax(f1s)])
    for name in results:
        results[name]["test@tuned"] = scores(y_te, test_probs[name], thr)
    print(f"Tuned threshold {thr:.3f}:", {k: round(v, 3) for k, v in results[best]["test@tuned"].items()})
    cm = confusion_matrix(y_te, (test_probs[best] >= thr).astype(int)).tolist()

    # ---- ROC curves
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in test_probs.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC {roc_auc_score(y_te, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves – test set")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "roc_curves.png")
    plt.close(fig)

    best_pipe = fitted[best]
    prep, mdl = best_pipe.named_steps["prep"], best_pipe.named_steps["model"]
    fnames = feature_names(prep)

    # ---- Model-native importance for every model
    native = {}
    for name, pipe in fitted.items():
        m = pipe.named_steps["model"]
        imp = np.abs(m.coef_[0]) if hasattr(m, "coef_") else m.feature_importances_
        native[name] = dict(sorted(zip(fnames, map(float, imp)), key=lambda kv: -kv[1]))
    lr = fitted["Logistic Regression"].named_steps["model"]
    lr_coefs = dict(sorted(zip(fnames, map(float, lr.coef_[0])), key=lambda kv: -abs(kv[1])))

    # ---- Permutation importance on raw business features (best model)
    perm = permutation_importance(best_pipe, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED)
    perm_imp = dict(sorted(zip(RAW_FEATURES, map(float, perm.importances_mean)), key=lambda kv: -kv[1]))

    # ---- SHAP
    Xt = pd.DataFrame(prep.transform(X_te), columns=fnames)
    explainer = shap.TreeExplainer(mdl)
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    shap_imp = dict(sorted(zip(fnames, map(float, np.abs(sv).mean(0))), key=lambda kv: -kv[1]))
    # display unscaled values on the beeswarm colour axis
    Xdisp = add_features(X_te).reset_index(drop=True)
    Xdisp_t = Xt.copy()
    for c in Xdisp_t.columns:
        if c in Xdisp.columns:
            Xdisp_t[c] = Xdisp[c].values
    plt.figure()
    shap.summary_plot(sv, Xdisp_t, show=False, max_display=15, plot_size=(8, 6))
    plt.title(f"SHAP summary – {best}")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_summary.png", bbox_inches="tight")
    plt.close("all")
    plt.figure()
    shap.summary_plot(sv, Xdisp_t, plot_type="bar", show=False, max_display=15, plot_size=(8, 6))
    plt.title(f"Mean |SHAP| – {best}")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_bar.png", bbox_inches="tight")
    plt.close("all")

    # ---- Partial dependence on raw features (pipeline recomputes engineered features)
    pdp_feats = ["Age", "NumOfProducts", "IsActiveMember", "Balance", "Tenure", "CreditScore"]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
    PartialDependenceDisplay.from_estimator(best_pipe, X_te, pdp_feats, ax=ax.ravel(), kind="average",
                                            grid_resolution=30, line_kw={"color": CHURN_C})
    fig.suptitle(f"Partial dependence of churn probability – {best}")
    fig.tight_layout()
    fig.savefig(FIGS / "partial_dependence.png")
    plt.close(fig)
    pdp_data = {}
    from sklearn.inspection import partial_dependence
    for f in pdp_feats:
        r = partial_dependence(best_pipe, X_te, [f], grid_resolution=30, kind="average")
        pdp_data[f] = {"x": [float(v) for v in r["grid_values"][0]], "y": [float(v) for v in r["average"][0]]}

    # ---- Persist
    joblib.dump({"models": fitted, "best": best}, MODELS / "models.joblib", compress=3)
    pd.DataFrame({"y_true": y_te.values, **{n: p for n, p in test_probs.items()}}).to_csv(
        MODELS / "test_scores.csv", index=False)
    meta = {"best_model": best, "threshold": thr, "results": results, "confusion_matrix_best": cm,
            "native_importance": native, "lr_coefficients": lr_coefs, "permutation_importance": perm_imp,
            "shap_importance": shap_imp, "pdp": pdp_data, "eda": eda_stats,
            "train_size": len(X_tr), "test_size": len(X_te), "feature_names": fnames,
            "feature_ranges": {c: [float(X[c].min()), float(X[c].max()), float(X[c].median())]
                               for c in X.columns if c not in ("Geography", "Gender")}}
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
    print("Saved models/, reports/figures/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "European_Bank.csv"))
    main(ap.parse_args().data)
