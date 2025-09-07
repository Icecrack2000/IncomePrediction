import json
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

PRIMARY_METRIC = "f1_macro"

DATA_KNOWN  = Path("einkommen_known_preprocessed.csv")
DATA_UNKNOWN = Path("einkommen_unknown_preprocessed.csv")

def load_data():
    if not DATA_KNOWN.exists() or not DATA_UNKNOWN.exists():
        raise FileNotFoundError("Missing preprocessed CSVs. Run preprocessing.py first.")
    df_known = pd.read_csv(DATA_KNOWN)
    df_unknown = pd.read_csv(DATA_UNKNOWN)
    # Expect columns: features..., Einkommen, Gewichtungsfaktor
    if "Einkommen" not in df_known.columns:
        raise ValueError("Expected 'Einkommen' column in known data.")
    if "Gewichtungsfaktor" not in df_known.columns:
        raise ValueError("Expected 'Gewichtungsfaktor' column in known data.")
    # Features = all columns except target and weight
    feature_cols = [c for c in df_known.columns if c not in ("Einkommen", "Gewichtungsfaktor")]
    X = df_known[feature_cols].values
    y = df_known["Einkommen"].values
    weights = df_known["Gewichtungsfaktor"].values
    # Unknown
    Xu = df_unknown[feature_cols].values
    return X, y, weights, Xu, feature_cols, df_unknown

def build_searches(random_state=42, n_jobs=-1):
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "balanced_accuracy": "balanced_accuracy",
        "roc_auc": "roc_auc",
    }

    logreg = LogisticRegression(max_iter=5000, random_state=42)
    grid_logreg = {
        "penalty": ["l1", "l2", "elasticnet"],
        "C": [0.01, 0.1, 1, 10, 100],
        "l1_ratio": [0.1, 0.5, 0.9],
    }

    tree = DecisionTreeClassifier(random_state=42)
    grid_tree = {
        "criterion": ["gini", "entropy"],
        "max_depth": [3, 5, 7, 9, None],
        "min_samples_leaf": [1, 5, 10, 20, 50],
        "min_samples_split": [2, 10, 20],
    }

    rf = RandomForestClassifier(random_state=42, n_jobs=n_jobs)
    grid_rf = {
        "n_estimators": list(range(100, 600, 100)),
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": list(range(5, 10)),
        "max_features": ["sqrt", "log2", None],
    }

    return (
        ("logreg", logreg, grid_logreg),
        ("tree", tree, grid_tree),
        ("rf", rf, grid_rf),
        scoring,
    )

def fit_search(name, estimator, grid, X, y, weights, scoring, cv, n_jobs=-1):
    if isinstance(estimator, LogisticRegression):
        penalties = grid.get("penalty", [])
        if "l1" in penalties or "elasticnet" in penalties:
            estimator.set_params(solver="saga")
        else:
            estimator.set_params(solver="lbfgs")
    gs = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        scoring=scoring,
        refit=PRIMARY_METRIC,
        cv=cv,
        n_jobs=n_jobs,
        verbose=0,
        return_train_score=False,
    )
    gs.fit(X, y, sample_weight=weights)
    return gs

def summarize_results(grid_name, gs):
    mean = gs.cv_results_
    row = {
        "model": grid_name,
        "best_params": json.dumps(gs.best_params_, ensure_ascii=False),
        "best_score_f1_macro": float(gs.best_score_),
    }
    # Try pulling means of other metrics for the best index
    idx = gs.best_index_
    for m in ["accuracy", "balanced_accuracy", "roc_auc"]:
        key = f"mean_test_{m}"
        row[f"best_score_{m}"] = float(mean[key][idx]) if key in mean else np.nan
    return row

def refit_and_predict_best(name, best_estimator, X, y, weights, Xu, unknown_df, out_name):
    # Refit on ALL known with weights
    best_estimator.fit(X, y, sample_weight=weights)
    # Predict proba if available; otherwise predict and set proba accordingly
    if hasattr(best_estimator, "predict_proba"):
        proba = best_estimator.predict_proba(Xu)[:, 1]
    else:
        preds = best_estimator.predict(Xu)
        # crude probas: 0/1
        proba = preds.astype(float)
    pred = (proba >= 0.5).astype(int)
    out = unknown_df.copy()
    if "Einkommen" in out.columns:
        out = out.drop(columns=["Einkommen"])
    out["Einkommen_pred"] = pred
    out["Einkommen_proba_gt50k"] = proba
    out.to_csv(out_name, index=False)
    print(f"✅ Saved predictions -> {out_name}")

def main():
    X, y, weights, Xu, feature_cols, unknown_df = load_data()
    searches = build_searches()
    (s_logreg, est_logreg, grid_logreg), (s_tree, est_tree, grid_tree), (s_rf, est_rf, grid_rf), scoring = searches

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results = []

    # Run three searches
    gs_log = fit_search(s_logreg, est_logreg, grid_logreg, X, y, weights, scoring, cv)
    results.append(summarize_results(s_logreg, gs_log))
    print(gs_log)
    gs_tree = fit_search(s_tree, est_tree, grid_tree, X, y, weights, scoring, cv)
    results.append(summarize_results(s_tree, gs_tree))

    gs_rf = fit_search(s_rf, est_rf, grid_rf, X, y, weights, scoring, cv)
    results.append(summarize_results(s_rf, gs_rf))

    # Save metrics summary
    df_res = pd.DataFrame(results).sort_values(by="best_score_f1_macro", ascending=False)
    df_res.to_csv("metrics_summary.csv", index=False)   
    print("\n=== CV summary (sorted by F1-macro) ===")
    print(df_res.to_string(index=False))

    # Identify best
    best_name = df_res.iloc[0]["model"]
    if best_name == "logreg":
        best_gs = gs_log
    elif best_name == "tree":
        best_gs = gs_tree
    else:
        best_gs = gs_rf

    print(f"\nBest model by CV {PRIMARY_METRIC}: {best_name} with params: {best_gs.best_params_}\n")

    # Refit best on all and label unknown
    refit_and_predict_best(best_name, best_gs.best_estimator_, X, y, weights, Xu, unknown_df, "einkommen_unknown_with_predictions_best.csv")

    # all model predictions for comparison
    refit_and_predict_best("logreg", gs_log.best_estimator_, X, y, weights, Xu, unknown_df, "einkommen_unknown_with_predictions_logreg.csv")
    refit_and_predict_best("tree", gs_tree.best_estimator_, X, y, weights, Xu, unknown_df, "einkommen_unknown_with_predictions_tree.csv")
    refit_and_predict_best("rf", gs_rf.best_estimator_, X, y, weights, Xu, unknown_df, "einkommen_unknown_with_predictions_rf.csv")

if __name__ == "__main__":
    main()
