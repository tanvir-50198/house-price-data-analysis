"""Data cleaning and model training (Python port of house_price_prediction.R)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

CATEGORICAL = ["driveway", "recreation", "fullbase", "gasheat", "aircon", "prefer"]
FEATURES = ["lotsize", "bedrooms", "bathrooms", "stories", "garage"] + CATEGORICAL


def _mode(s):
    return s.dropna().value_counts().index[0]


def clean(df_raw: pd.DataFrame):
    """Same steps as the R script. Returns the cleaned frame and a list of (step, detail)."""
    log = []
    df = df_raw.drop(columns=["rownames"], errors="ignore").copy()
    log.append(("Load", f"{len(df)} homes, {df.shape[1]} columns. Row-number column dropped."))

    df.loc[[9, 49, 99], "price"] = np.nan
    df.loc[[19, 69, 149], "lotsize"] = np.nan
    df.loc[[29, 89, 179], "driveway"] = np.nan
    df.loc[[39, 119, 199], "aircon"] = np.nan
    discard = len(df.dropna())
    log.append(("Missing values", f"12 values blanked on purpose. Discarding them would leave {discard} rows, "
                "so they are filled instead: mean for numbers, most common value for yes/no."))
    for c in ["price", "lotsize"]:
        df[c] = df[c].fillna(df[c].mean())
    for c in ["driveway", "aircon"]:
        df[c] = df[c].fillna(_mode(df[c]))

    df.loc[[14, 79, 199], "bathrooms"] = [10, -2, 15]
    df.loc[[24, 99, 249], "aircon"] = ["maybe", "unknown", "abc"]
    ok = df["bathrooms"].between(1, 4)
    df.loc[~ok, "bathrooms"] = df.loc[ok, "bathrooms"].median()
    valid = df["aircon"].isin(["yes", "no"])
    df.loc[~valid, "aircon"] = _mode(df.loc[valid, "aircon"])
    log.append(("Bad values", "Bathrooms outside 1–4 become the median. Air conditioning values other than yes/no become the most common answer."))

    bad = int((df[["price", "lotsize", "bedrooms", "bathrooms", "stories"]] <= 0).sum().sum() + (df.garage < 0).sum())
    log.append(("Checks", f"{bad} invalid values remain after cleaning."))

    for c in CATEGORICAL:
        df[c] = (df[c] == "yes").astype(int)
    df["price_log"] = np.log(df["price"])
    log.append(("Encoding", "yes/no columns become 1/0. log(price) is added as price_log."))

    q1, q3 = df.price.quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n_out = int(((df.price < lo) | (df.price > hi)).sum())
    log.append(("Outliers", f"The IQR rule flags {n_out} homes above {hi:,.0f}. They are kept in the model."))
    return df, log, {"outliers": n_out, "upper": hi}


def _aic(train, cols):
    X = sm.add_constant(train[cols]) if cols else np.ones((len(train), 1))
    rss = sm.OLS(train["price"], X).fit().ssr
    return len(train) * np.log(rss / len(train)) + 2 * (len(cols) + 1)


def stepwise(train, features):
    sel, best = list(features), _aic(train, list(features))
    while True:
        moves = [(_aic(train, [f for f in sel if f != c]), "drop", c) for c in sel]
        moves += [(_aic(train, sel + [c]), "add", c) for c in features if c not in sel]
        score, kind, col = min(moves)
        if score >= best - 1e-9:
            return sel
        best = score
        sel = [f for f in sel if f != col] if kind == "drop" else sel + [col]


def train_model(df, seed=42):
    train = df.sample(frac=0.8, random_state=seed)
    test = df.drop(train.index)
    sel = stepwise(train, FEATURES)
    model = sm.OLS(train["price"], sm.add_constant(train[sel])).fit()
    pred = model.predict(sm.add_constant(test[sel], has_constant="add"))
    err = test.price - pred
    metrics = {
        "r2_train": model.rsquared, "adj_r2": model.rsquared_adj,
        "r2_test": 1 - (err**2).sum() / ((test.price - test.price.mean()) ** 2).sum(),
        "rmse": float(np.sqrt((err**2).mean())), "mae": float(err.abs().mean()),
        "n_train": len(train), "n_test": len(test),
    }
    return model, sel, metrics, test.assign(predicted=pred)


def predict_price(model, selected, values: dict):
    row = pd.DataFrame([{c: values[c] for c in selected}])
    return max(float(model.predict(sm.add_constant(row, has_constant="add"))[0]), 0.0)
