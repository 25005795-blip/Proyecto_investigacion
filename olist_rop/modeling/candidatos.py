"""Candidatos del paso 2: todos entregan la DISTRIBUCIÓN log-normal del lead time (μ, σ en log-días).

Familias
  Punto + modelo de variabilidad (protocolo, 7.0): lineal, random_forest, xgboost, lightgbm, mlp_punto
  Distribución nativa: qrf (cuantiles), xgboost_aft (supervivencia, usa pedidos censurados),
                       lightgbm_cuantil (p50 y p90), catboost (RMSEWithUncertainty),
                       ngboost (LogNormal), mlp_dist (red que predice μ y σ)

Hiperparámetros comunes (atacan el anclaje al pasado; ver notebook 11.0):
  objetivo  : "abs" = log(lead time) · "rel" = log(lead time) − log(plazo prometido)
  vida_media: peso por antigüedad 0.5^(edad/vida_media) (None = sin peso)
  ventana   : solo los últimos `ventana` días de entrenamiento (None = todo el historial)

Anti-fuga: todo se ajusta con las filas de entrenamiento del pliegue; la variabilidad de los
modelos de punto se aprende con errores fuera de muestra DENTRO del entrenamiento (últimos 60 días).
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from olist_rop.modeling.train import construir_pipeline, SEMILLA

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
T, E = "order_purchase_timestamp", "order_delivered_customer_date"
K_SIGMA = np.sqrt(np.pi / 2)
FAMILIAS_PUNTO = ["lineal", "random_forest", "xgboost", "lightgbm", "mlp_punto"]
FAMILIAS_NATIVAS = ["qrf", "xgboost_aft", "lightgbm_cuantil", "catboost", "ngboost", "mlp_dist"]
FAMILIAS = FAMILIAS_PUNTO + FAMILIAS_NATIVAS


# ----------------------------------------------------------------------------- utilidades
def pesos_antiguedad(f, idx, inicio, vida_media):
    if not vida_media:
        return None
    edad = (pd.Timestamp(inicio) - f.loc[idx, T]).dt.total_seconds().values / 86400
    return 0.5 ** (edad / vida_media)


def desplazamiento(f, idx, objetivo):
    return np.log(f.loc[idx, "plazo_prometido_dias"].values) if objetivo == "rel" else 0.0


def preparar_matriz(num, cat, min_frec, escalar=False):
    pn = Pipeline([("imp", SimpleImputer(strategy="median"))] + ([("esc", StandardScaler())] if escalar else []))
    pc = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="faltante")),
                   ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                          min_frequency=min_frec))])
    return ColumnTransformer([("num", pn, num), ("cat", pc, cat)], verbose_feature_names_out=False)


def _modelo_variabilidad():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=300, learning_rate=.05, max_depth=4, min_child_weight=20,
                        subsample=.8, colsample_bytree=.8, n_jobs=-1, random_state=SEMILLA)


# ----------------------------------------------------------------------------- redes
def _mlp(n_num, cardinalidades, hp, salida):
    import keras
    from keras import layers
    keras.utils.set_random_seed(SEMILLA)
    x_num = keras.Input((n_num,), name="num")
    entradas, partes = [x_num], [x_num]
    for j, card in enumerate(cardinalidades):
        xc = keras.Input((1,), name=f"cat{j}")
        dim = int(min(16, max(2, round(1.6 * card ** .56))))
        e = layers.Flatten()(layers.Embedding(card + 2, dim)(xc))
        entradas.append(xc); partes.append(e)
    h = layers.Concatenate()(partes)
    for _ in range(hp["capas"]):
        h = layers.Dense(hp["unidades"], activation="relu")(h)
        if hp["dropout"] > 0:
            h = layers.Dropout(hp["dropout"])(h)
    out = layers.Dense(1 if salida == "punto" else 2)(h)
    m = keras.Model(entradas, out)

    def nll(yt, yp):
        import keras.ops as K
        mu, log_s = yp[:, 0], K.clip(yp[:, 1], -3.0, 1.0)
        return K.mean(log_s + 0.5 * K.square((yt[:, 0] - mu) / K.exp(log_s)))
    m.compile(keras.optimizers.Adam(hp["lr"]), loss="mae" if salida == "punto" else nll)
    return m


def _entradas_mlp(Xt, n_num):
    d = {"num": Xt[:, :n_num].astype("float32")}
    for j in range(Xt.shape[1] - n_num):
        d[f"cat{j}"] = (Xt[:, n_num + j] + 1).astype("int32")   # -1 (desconocida) -> 0
    return d


class Candidato:
    def __init__(self, familia, hp, num, cat, objetivo="abs", vida_media=None, ventana=None,
                 min_frec=100, dias_variabilidad=60):
        assert familia in FAMILIAS, familia
        self.familia, self.hp, self.num, self.cat = familia, dict(hp), list(num), list(cat)
        self.objetivo, self.vida_media, self.ventana = objetivo, vida_media, ventana
        self.min_frec, self.dias_var = min_frec, dias_variabilidad

    # ------------------------------------------------------------------ ajuste genérico
    def _filas(self, f, ent, inicio):
        m = ent.copy()
        if self.ventana:
            m &= f[T] >= pd.Timestamp(inicio) - pd.Timedelta(days=self.ventana)
        return f.index[m]

    def _y(self, f, idx):
        return f.loc[idx, "y_log"].values - desplazamiento(f, idx, self.objetivo)

    def _ajustar_punto(self, f, idx, inicio):
        w = pesos_antiguedad(f, idx, inicio, self.vida_media)
        cols = self.num + self.cat
        if self.familia == "mlp_punto":
            return self._ajustar_mlp(f, idx, w, "punto")
        tipo = {"lineal": "lineal", "random_forest": "random_forest", "xgboost": "xgboost"}.get(self.familia)
        if tipo:
            pipe = construir_pipeline(tipo, "regresion", self.num, self.cat, min_frecuencia=self.min_frec, **self.hp)
            fit_kw = {"modelo__sample_weight": w} if w is not None else {}
            return pipe.fit(f.loc[idx, cols], self._y(f, idx), **fit_kw)
        if self.familia == "lightgbm":
            from lightgbm import LGBMRegressor
            pipe = Pipeline([("prep", preparar_matriz(self.num, self.cat, self.min_frec)),
                             ("modelo", LGBMRegressor(**self.hp, subsample_freq=1, verbose=-1, n_jobs=-1, random_state=SEMILLA))])
            fit_kw = {"modelo__sample_weight": w} if w is not None else {}
            return pipe.fit(f.loc[idx, cols], self._y(f, idx), **fit_kw)
        raise ValueError(self.familia)

    def _predecir_punto(self, modelo, f, idx):
        if self.familia == "mlp_punto":
            return self._predecir_mlp(modelo, f, idx)[0]
        return modelo.predict(f.loc[idx, self.num + self.cat])

    def _ajustar_mlp(self, f, idx, w, salida):
        import keras
        prep = preparar_matriz(self.num, self.cat, self.min_frec, escalar=True)
        Xt = prep.fit_transform(f.loc[idx, self.num + self.cat])
        n_num = len(self.num)
        card = [len(c) + 1 for c in prep.named_transformers_["cat"].named_steps["ord"].categories_]
        red = _mlp(n_num, card, self.hp, salida)
        y = self._y(f, idx)
        orden = np.argsort(f.loc[idx, T].values)            # validación interna = último 10 % por fecha
        corte = int(.9 * len(orden))
        tr_i, va_i = orden[:corte], orden[corte:]
        X = _entradas_mlp(Xt, n_num)
        sel = lambda d, i: {k: v[i] for k, v in d.items()}
        red.fit(sel(X, tr_i), y[tr_i, None] if salida == "dist" else y[tr_i], sample_weight=None if w is None else w[tr_i],
                validation_data=(sel(X, va_i), y[va_i, None] if salida == "dist" else y[va_i]),
                epochs=60, batch_size=self.hp["batch"], verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
        return (prep, red, n_num)

    def _predecir_mlp(self, modelo, f, idx):
        prep, red, n_num = modelo
        p = red.predict(_entradas_mlp(prep.transform(f.loc[idx, self.num + self.cat]), n_num), verbose=0, batch_size=4096)
        if p.shape[1] == 1:
            return p[:, 0], None
        return p[:, 0], np.exp(np.clip(p[:, 1], -3.0, 1.0))

    # ------------------------------------------------------------------ API pública
    def fit(self, f, ent, inicio):
        idx = self._filas(f, ent, inicio)
        self.inicio_ = pd.Timestamp(inicio)
        fam = self.familia
        if fam in FAMILIAS_PUNTO:
            # (1) variabilidad: punto ajustado hasta (fin − dias_var), errores en los últimos dias_var
            fin = f.loc[idx, T].max()
            corte = fin - pd.Timedelta(days=self.dias_var)
            sub = idx[(f.loc[idx, T] < corte).values & (f.loc[idx, E] < corte).values]
            hold = idx[(f.loc[idx, T] >= corte).values]
            m_sub = self._ajustar_punto(f, sub, corte)
            r = np.abs(self._y(f, hold) - self._predecir_punto(m_sub, f, hold))
            self.var_ = Pipeline([("prep", preparar_matriz(self.num, self.cat, self.min_frec)),
                                  ("modelo", _modelo_variabilidad())]).fit(f.loc[hold, self.num + self.cat], r)
            # (2) punto con todo el entrenamiento
            self.modelo_ = self._ajustar_punto(f, idx, inicio)
            return self
        w = pesos_antiguedad(f, idx, inicio, self.vida_media)
        X = f.loc[idx, self.num + self.cat]
        y = self._y(f, idx)
        if fam == "qrf":
            from quantile_forest import RandomForestQuantileRegressor
            self.modelo_ = Pipeline([("prep", preparar_matriz(self.num, self.cat, self.min_frec)),
                                     ("modelo", RandomForestQuantileRegressor(**{"n_estimators": 200, "n_jobs": -1,
                                                                                 "random_state": SEMILLA, **self.hp}))])
            self.modelo_.fit(X, y, **({"modelo__sample_weight": w} if w is not None else {}))
        elif fam == "lightgbm_cuantil":
            from lightgbm import LGBMRegressor
            self.modelo_ = {}
            for a in (.5, .9):
                p = Pipeline([("prep", preparar_matriz(self.num, self.cat, self.min_frec)),
                              ("modelo", LGBMRegressor(objective="quantile", alpha=a, subsample_freq=1, verbose=-1,
                                                       n_jobs=-1, random_state=SEMILLA, **self.hp))])
                self.modelo_[a] = p.fit(X, y, **({"modelo__sample_weight": w} if w is not None else {}))
        elif fam == "catboost":
            from catboost import CatBoostRegressor
            Xc = X.copy()
            Xc[self.cat] = Xc[self.cat].astype(str)
            self.modelo_ = CatBoostRegressor(loss_function="RMSEWithUncertainty", verbose=0, random_seed=SEMILLA,
                                             thread_count=-1, cat_features=self.cat, allow_writing_files=False,
                                             **self.hp)
            self.modelo_.fit(Xc, y, sample_weight=w)
        elif fam == "ngboost":
            from ngboost import NGBRegressor
            from ngboost.distns import LogNormal
            from sklearn.tree import DecisionTreeRegressor
            self.prep_ = preparar_matriz(self.num, self.cat, self.min_frec).fit(X)
            base = DecisionTreeRegressor(criterion="friedman_mse", max_depth=self.hp["profundidad"], random_state=SEMILLA)
            self.modelo_ = NGBRegressor(Dist=LogNormal, Base=base, n_estimators=self.hp["n_estimators"],
                                        learning_rate=self.hp["learning_rate"], minibatch_frac=self.hp["minibatch_frac"],
                                        verbose=False, random_state=SEMILLA)
            self.modelo_.fit(self.prep_.transform(X), np.exp(y), sample_weight=w)
        elif fam == "xgboost_aft":
            import xgboost as xgb
            # incluye pedidos comprados antes del inicio y AÚN NO entregados: censurados por la derecha
            todos = f[(f[T] < self.inicio_)]
            if self.ventana:
                todos = todos[todos[T] >= self.inicio_ - pd.Timedelta(days=self.ventana)]
            entregado = todos[E] < self.inicio_
            lt_obs = np.where(entregado, todos.lead_time_dias,
                              (self.inicio_ - todos[T]).dt.total_seconds() / 86400)
            base_t = np.exp(desplazamiento(f, todos.index, self.objetivo))
            self.prep_ = preparar_matriz(self.num, self.cat, self.min_frec).fit(todos[self.num + self.cat])
            d = xgb.DMatrix(self.prep_.transform(todos[self.num + self.cat]),
                            weight=pesos_antiguedad(f, todos.index, inicio, self.vida_media))
            d.set_float_info("label_lower_bound", lt_obs / base_t)
            d.set_float_info("label_upper_bound", np.where(entregado, lt_obs / base_t, np.inf))
            hp = dict(self.hp)
            n = hp.pop("n_estimators")
            params = {"objective": "survival:aft", "aft_loss_distribution": "normal", "tree_method": "hist",
                      "seed": SEMILLA, "nthread": -1, **hp}
            self.modelo_ = xgb.train(params, d, n)
            self.n_censurados_ = int((~entregado).sum())
        elif fam == "mlp_dist":
            self.modelo_ = self._ajustar_mlp(f, idx, w, "dist")
        return self

    def predict_dist(self, f, idx):
        """μ y σ (log-días, absolutos) de la distribución log-normal de cada pedido."""
        fam = self.familia
        X = f.loc[idx, self.num + self.cat]
        if fam in FAMILIAS_PUNTO:
            mu = self._predecir_punto(self.modelo_, f, idx)
            s = K_SIGMA * self.var_.predict(X)
        elif fam == "qrf":
            q = self.modelo_[-1].predict(self.modelo_[0].transform(X), quantiles=[.5, .9])
            mu, s = q[:, 0], (q[:, 1] - q[:, 0]) / norm.ppf(.9)
        elif fam == "lightgbm_cuantil":
            q50, q90 = self.modelo_[.5].predict(X), self.modelo_[.9].predict(X)
            mu, s = q50, (q90 - q50) / norm.ppf(.9)
        elif fam == "catboost":
            Xc = X.copy()
            Xc[self.cat] = Xc[self.cat].astype(str)
            p = self.modelo_.predict(Xc)
            mu, s = p[:, 0], np.sqrt(np.maximum(p[:, 1], 1e-6))
        elif fam == "ngboost":
            d = self.modelo_.pred_dist(self.prep_.transform(X))
            mu, s = np.log(d.params["scale"]), d.params["s"]
        elif fam == "xgboost_aft":
            import xgboost as xgb
            mu = np.log(self.modelo_.predict(xgb.DMatrix(self.prep_.transform(X))))
            s = np.full(len(idx), self.hp["aft_loss_distribution_scale"])
        elif fam == "mlp_dist":
            mu, s = self._predecir_mlp(self.modelo_, f, idx)
        mu = np.asarray(mu, float) + desplazamiento(f, idx, self.objetivo)
        return mu, np.clip(np.asarray(s, float), .05, 2.0)
