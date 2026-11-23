"""Paso 2 del protocolo: búsqueda de hiperparámetros con Optuna y validación cruzada temporal.

Objetivo de cada configuración: promedio, en los pliegues internos I1–I3 (2017), de la pérdida
pinball media (τ = 0.5, 0.9, 0.95) en días. Los bloques de evaluación de 2018 NO se usan.

Uso:
    python -m olist_rop.modeling.busqueda lineal xgboost lightgbm
    python -m olist_rop.modeling.busqueda --n-trials 2 --rapido lineal      # prueba de humo
Los estudios se guardan en data/interim/optuna_paso2.db (se pueden retomar).
"""

import json
import time
import warnings

from loguru import logger
import numpy as np
import optuna
import pandas as pd
import typer

from olist_rop import protocolo as PR
from olist_rop.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from olist_rop.modeling import cv
from olist_rop.modeling.candidatos import FAMILIAS, Candidato

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
ALMACEN = f"sqlite:///{(INTERIM_DATA_DIR / 'optuna_paso2.db').as_posix()}"

# presupuesto (n.º de configuraciones) según el protocolo; ngboost reducido por cómputo (desviación registrada)
PRESUPUESTO = {"lineal": 15, "random_forest": 30, "qrf": 30, "xgboost": 60, "xgboost_aft": 60,
               "lightgbm": 60, "lightgbm_cuantil": 60, "catboost": 60, "ngboost": 12,
               "mlp_punto": 25, "mlp_dist": 25}
# tope de tiempo por familia (minutos), para acotar el cómputo total
TIEMPO_MAX = {"lineal": 15, "random_forest": 60, "qrf": 60, "xgboost": 60, "xgboost_aft": 45,
              "lightgbm": 45, "lightgbm_cuantil": 45, "catboost": 90, "ngboost": 90,
              "mlp_punto": 90, "mlp_dist": 75}


def sugerir(trial: optuna.Trial, familia: str, rapido: bool = False):
    s = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    flt, it, cat = s
    comunes = {"objetivo": cat("objetivo", ["abs", "rel"]),
               "vida_media": cat("vida_media", [0, 30, 60, 120, 240]) or None,
               "ventana": cat("ventana", [0, 180, 365]) or None}
    n_max = 200 if rapido else None
    if familia == "lineal":
        hp = {"alpha": flt("alpha", 1e-2, 1e2, log=True)}
    elif familia in ("random_forest", "qrf"):
        hp = {"max_features": flt("max_features", .2, .6), "min_samples_leaf": it("min_samples_leaf", 5, 100, log=True),
              "max_depth": cat("max_depth", [0, 12, 20]) or None}
        if rapido:
            hp["n_estimators"] = 30
    elif familia == "xgboost":
        hp = {"n_estimators": n_max or it("n_estimators", 200, 1200, step=100), "learning_rate": flt("learning_rate", .01, .2, log=True),
              "max_depth": it("max_depth", 3, 9), "min_child_weight": flt("min_child_weight", 1, 50, log=True),
              "subsample": flt("subsample", .6, 1), "colsample_bytree": flt("colsample_bytree", .4, 1),
              "reg_lambda": flt("reg_lambda", .5, 20, log=True)}
    elif familia == "xgboost_aft":
        hp = {"n_estimators": n_max or it("n_estimators", 200, 1200, step=100), "eta": flt("eta", .01, .2, log=True),
              "max_depth": it("max_depth", 3, 9), "min_child_weight": flt("min_child_weight", 1, 50, log=True),
              "subsample": flt("subsample", .6, 1), "colsample_bytree": flt("colsample_bytree", .4, 1),
              "lambda": flt("lambda", .5, 20, log=True), "aft_loss_distribution_scale": flt("aft_scale", .2, 1.0)}
    elif familia in ("lightgbm", "lightgbm_cuantil"):
        hp = {"n_estimators": n_max or it("n_estimators", 200, 1500, step=100), "learning_rate": flt("learning_rate", .01, .2, log=True),
              "num_leaves": it("num_leaves", 15, 255, log=True), "min_child_samples": it("min_child_samples", 10, 300, log=True),
              "subsample": flt("subsample", .6, 1), "colsample_bytree": flt("colsample_bytree", .4, 1),
              "reg_lambda": flt("reg_lambda", 1e-3, 10, log=True)}
    elif familia == "catboost":
        hp = {"iterations": n_max or it("iterations", 300, 1500, step=100), "learning_rate": flt("learning_rate", .02, .2, log=True),
              "depth": it("depth", 4, 9), "l2_leaf_reg": flt("l2_leaf_reg", 1, 20, log=True)}
    elif familia == "ngboost":
        hp = {"n_estimators": 50 if rapido else it("n_estimators", 200, 600, step=100), "learning_rate": flt("learning_rate", .01, .1, log=True),
              "minibatch_frac": flt("minibatch_frac", .5, 1.0), "profundidad": it("profundidad", 3, 5)}
    elif familia in ("mlp_punto", "mlp_dist"):
        hp = {"capas": it("capas", 2, 3), "unidades": cat("unidades", [64, 128, 256]), "dropout": flt("dropout", 0, .3),
              "lr": flt("lr", 3e-4, 3e-3, log=True), "batch": cat("batch", [512, 1024])}
    else:
        raise ValueError(familia)
    return hp, comunes


def evaluar(f, familia, hp, comunes, num, cat_cols, trial=None):
    filas = []
    for paso, (n, ent, ev) in enumerate(cv.pliegues_internos(f)):
        inicio = dict((a, b) for a, b, _ in PR.PLIEGUES_INTERNOS)[n]
        num_f = cv.conjunto_lineal(f.loc[ent], num)[0] if familia == "lineal" else num
        cand = Candidato(familia, hp, num_f, cat_cols, min_frec=cv.MIN_FRECUENCIA, **comunes).fit(f, ent, inicio)
        mu, s = cand.predict_dist(f, f.index[ev])
        m = cv.metricas_distribucion(f.loc[ev, "lead_time_dias"], mu, s)
        filas.append({"pliegue": n, **m})
        if trial is not None:
            trial.report(float(np.mean([r["pinball_medio"] for r in filas])), paso)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return pd.DataFrame(filas)


app = typer.Typer()


@app.command()
def main(familias: list[str], n_trials: int = typer.Option(None), rapido: bool = False,
         estudio_sufijo: str = ""):
    f = pd.read_parquet(PROCESSED_DATA_DIR / "features_pedidos.parquet")
    num = json.load(open(PROCESSED_DATA_DIR / "feature_sets.json", encoding="utf-8"))["numericas_arboles"]
    for familia in familias:
        assert familia in FAMILIAS, familia
        estudio = optuna.create_study(study_name=familia + estudio_sufijo, storage=ALMACEN, load_if_exists=True,
                                      direction="minimize", sampler=optuna.samplers.TPESampler(seed=PR_SEMILLA),
                                      pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
        hechos = len([t for t in estudio.trials if t.state.is_finished()])
        objetivo_n = n_trials or PRESUPUESTO[familia]
        faltan = max(0, objetivo_n - hechos)
        logger.info(f"{familia}: {hechos} configuraciones previas, faltan {faltan}")

        def objetivo(trial):
            hp, comunes = sugerir(trial, familia, rapido)
            t0 = time.time()
            res = evaluar(f, familia, hp, comunes, num, cv.CAT_CV, trial)
            trial.set_user_attr("pliegues", res.round(4).to_dict("records"))
            trial.set_user_attr("segundos", round(time.time() - t0, 1))
            for k in ["MAE", "sesgo", "pinball_90", "pinball_95", "cobertura_80", "cobertura_90"]:
                trial.set_user_attr(k, float(res[k].mean()))
            trial.set_user_attr("pinball_desv", float(res.pinball_medio.std()))
            return float(res.pinball_medio.mean())

        t0 = time.time()
        estudio.optimize(objetivo, n_trials=faltan, timeout=None if rapido else TIEMPO_MAX[familia] * 60,
                         catch=(Exception,), gc_after_trial=True)
        ok = [t for t in estudio.trials if t.state == optuna.trial.TrialState.COMPLETE]
        mejor = min(ok, key=lambda t: t.value) if ok else None
        logger.success(f"{familia}: {len(ok)} completas · {time.time() - t0:.0f} s · mejor pinball "
                       f"{mejor.value:.4f}" if mejor else f"{familia}: sin configuraciones completas")


PR_SEMILLA = 42

if __name__ == "__main__":
    app()
