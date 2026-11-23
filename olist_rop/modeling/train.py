"""Pipelines, métricas y utilidades de entrenamiento para los 3 modelos del proyecto.

Modelos (los más usados en la literatura revisada para entregas tardías):
  - Regresión Lineal (Ridge) / Regresión Logística
  - Random Forest
  - XGBoost
Cada uno en versión de REGRESIÓN (objetivo y_log = log(lead_time_dias)) y de
CLASIFICACIÓN (objetivo `tarde`).

Anti-fuga (T5): imputación, escalado y codificación viven DENTRO del Pipeline, así que
se ajustan solo con los datos con que se llama a .fit() (train, o train+valid al refit).
"""

import json
from pathlib import Path

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import typer
from xgboost import XGBClassifier, XGBRegressor

from olist_rop.config import MODELS_DIR, PROCESSED_DATA_DIR

SEMILLA = 42


# ----------------------------------------------------------------------------- datos
def cargar_features(path: Path = PROCESSED_DATA_DIR):
    f = pd.read_parquet(path / "features_pedidos.parquet")
    with open(path / "feature_sets.json", encoding="utf-8") as fh:
        conjuntos = json.load(fh)
    # control de calidad: una variable casi vacía indica un archivo corrupto/obsoleto
    falt = f[conjuntos["numericas_arboles"]].isna().mean()
    if (falt >= .05).any():
        raise ValueError(f"features_pedidos.parquet con variables casi vacías: "
                         f"{falt[falt >= .05].round(3).to_dict()}. Re-ejecutar el notebook 4.0.")
    return f, conjuntos


# ----------------------------------------------------------------------------- pipelines
def preprocesador(num: list, cat: list, lineal: bool, min_frecuencia=None) -> ColumnTransformer:
    """Lineal: mediana + escalado y one-hot. Árboles: mediana y códigos ordinales.

    `min_frecuencia`: las categorías con menos casos EN LOS DATOS DE AJUSTE se agrupan como
    "infrecuentes" (agrupación de categorías raras dentro de cada pliegue, sin fuga)."""
    if lineal:
        pn = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                       ("esc", StandardScaler())])
        pc = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="faltante")),
                       ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                             min_frequency=min_frecuencia or 30,
                                             sparse_output=False))])
    else:
        pn = SimpleImputer(strategy="median")
        pc = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="faltante")),
                       ("ord", OrdinalEncoder(handle_unknown="use_encoded_value",
                                              unknown_value=-1, min_frequency=min_frecuencia))])
    return ColumnTransformer([("num", pn, num), ("cat", pc, cat)], verbose_feature_names_out=False)


def estimador(nombre: str, tarea: str, **params):
    reg = tarea == "regresion"
    if nombre == "lineal":
        return Ridge(**params) if reg else LogisticRegression(max_iter=3000, **params)
    if nombre == "random_forest":
        base = dict(n_estimators=200, n_jobs=-1, random_state=SEMILLA)
        return (RandomForestRegressor if reg else RandomForestClassifier)(**{**base, **params})
    if nombre == "xgboost":
        base = dict(tree_method="hist", n_jobs=-1, random_state=SEMILLA)
        if not reg:
            base["eval_metric"] = "logloss"
        return (XGBRegressor if reg else XGBClassifier)(**{**base, **params})
    raise ValueError(nombre)


def construir_pipeline(nombre: str, tarea: str, num: list, cat: list, min_frecuencia=None,
                       **params) -> Pipeline:
    return Pipeline([("prep", preprocesador(num, cat, lineal=nombre == "lineal",
                                            min_frecuencia=min_frecuencia)),
                     ("modelo", estimador(nombre, tarea, **params))])


# ----------------------------------------------------------------------------- métricas
def metricas_regresion(y_dias, pred_dias) -> dict:
    y, p = np.asarray(y_dias, float), np.asarray(pred_dias, float)
    return {"MAE": mean_absolute_error(y, p), "MedAE": float(np.median(np.abs(y - p))),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R2": r2_score(y, p),
            "sesgo": float(p.mean() - y.mean()),
            "MAE_log": mean_absolute_error(np.log(y), np.log(np.clip(p, 1e-3, None)))}


def metricas_clasificacion(y, prob) -> dict:
    y, p = np.asarray(y, int), np.clip(np.asarray(prob, float), 1e-6, 1 - 1e-6)
    orden = np.argsort(-p)
    top = max(1, int(.10 * len(p)))
    return {"PR_AUC": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p),
            "Lift_top10": y[orden[:top]].mean() / y.mean(),
            "tasa_real": y.mean(), "prob_media": p.mean()}


def predecir_dias(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """El modelo de regresión predice y_log; se vuelve a días con exp (≈ mediana)."""
    return np.exp(pipe.predict(X))


# ----------------------------------------------------------------------------- guardar
def guardar_modelo(pipe: Pipeline, nombre: str, meta: dict):
    joblib.dump(pipe, MODELS_DIR / f"{nombre}.joblib")
    with open(MODELS_DIR / f"{nombre}.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, default=str)
    logger.success(f"Modelo guardado: {MODELS_DIR / nombre}.joblib")


app = typer.Typer()


@app.command()
def main():
    """Reentrena los champions provisionales guardados en models/*.json con train+valid."""
    f, _ = cargar_features()
    for meta_path in MODELS_DIR.glob("champion_*.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pipe = construir_pipeline(meta["modelo"], meta["tarea"], meta["num"], meta["cat"],
                                  **meta["hiperparametros"])
        d = f[f.particion.isin(["train", "valid"])]
        pipe.fit(d[meta["num"] + meta["cat"]], d[meta["objetivo"]])
        guardar_modelo(pipe, meta_path.stem, meta)


if __name__ == "__main__":
    app()
