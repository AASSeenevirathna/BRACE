"""BRACE starter: data check + three baselines. Edit CONFIG after looking at your dataset."""
import pandas as pd, numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, matthews_corrcoef, confusion_matrix
from xgboost import XGBClassifier

CONFIG = dict(path="aion_features.csv", label="label", account_id="account_id", seed=42)

def check(df, c):
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])
    print("Duplicate rows:", df.duplicated().sum())
    print("Label counts:\n", df[c["label"]].value_counts(normalize=True))

def split(df, c):
    # Split by account so no account appears in both train and test
    groups = df[c["account_id"]] if c["account_id"] in df else np.arange(len(df))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=c["seed"])
    tr, te = next(gss.split(df, groups=groups))
    return df.iloc[tr], df.iloc[te]

def main(c=CONFIG):
    df = pd.read_csv(c["path"]); check(df, c)
    train, test = split(df, c)
    drop = [x for x in (c["label"], c["account_id"]) if x in df]
    Xtr, ytr = train.drop(columns=drop), train[c["label"]]
    Xte, yte = test.drop(columns=drop), test[c["label"]]
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=c["seed"]),
        "xgboost": XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=c["seed"]),
    }
    for name, m in models.items():
        m.fit(Xtr, ytr); prob = m.predict_proba(Xte)[:, 1]; pred = prob >= 0.5
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        print(f"{name}: PR-AUC={average_precision_score(yte, prob):.3f} "
              f"MCC={matthews_corrcoef(yte, pred):.3f} FPR={fp/(fp+tn):.3f} FNR={fn/(fn+tp):.3f}")

if __name__ == "__main__":
    main()
