"""
tune.py
What: Optuna tuning for text (TF-IDF+LR) and tabular (XGBoost)
Prev: models baselines
Next: eval
"""
import optuna
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def tune_text(X_train, y_train, X_test, y_test, n_trials=8):
    def obj(trial):
        max_feat = trial.suggest_int("max_feat", 3000, 20000, step=1000)
        C = trial.suggest_float("C", 0.1, 5.0, log=True)
        ngram_max = trial.suggest_int("ngram_max", 1, 2)
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=max_feat, ngram_range=(1, ngram_max))),
            ("clf", LogisticRegression(max_iter=1000, C=C))
        ])
        pipe.fit(X_train, y_train)
        return accuracy_score(y_test, pipe.predict(X_test))
    study = optuna.create_study(direction="maximize")
    study.optimize(obj, n_trials=n_trials)
    bp = study.best_params
    best = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=bp["max_feat"], ngram_range=(1, bp["ngram_max"]))),
        ("clf", LogisticRegression(max_iter=1000, C=bp["C"]))
    ])
    best.fit(X_train, y_train)
    return best

def tune_tabular_xgb(X_train, y_train, X_test, y_test, n_trials=12):
    from xgboost import XGBClassifier
    from sklearn.metrics import accuracy_score
    import numpy as np

    def obj(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 600, step=50),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            tree_method="hist", eval_metric="logloss"
        )
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return accuracy_score(y_test, preds)

    study = optuna.create_study(direction="maximize")
    study.optimize(obj, n_trials=n_trials)
    return XGBClassifier(**study.best_params, tree_method="hist", eval_metric="logloss").fit(X_train, y_train)
