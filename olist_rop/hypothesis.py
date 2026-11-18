"""Pruebas de hipótesis sobre las réplicas Monte Carlo (notebook 9.0).

H1: a igual inventario promedio, la política dinámica reduce los quiebres y mejora el
nivel de servicio frente a la clásica.

Estrategia "a igual inventario": para cada categoría y política, los 7 valores de z trazan
una curva (inventario promedio, métrica). Se interpola cada curva en una grilla común de
inventario (la intersección de los rangos de las políticas) y se promedia la diferencia
dinámica − referencia. Las réplicas se re-muestrean de forma PAREADA (mismos índices para
todas las políticas y z, respetando los números aleatorios comunes) para obtener intervalos.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

METRICAS_H1 = {"csl": "greater", "fill_rate": "greater", "dias_quiebre": "less"}


def cubo(rep_cat: pd.DataFrame, politicas, z_grid, cols) -> dict:
    """Arreglos (P, Z, R) por métrica para una categoría y un Q."""
    out = {}
    piv = rep_cat.set_index(["politica", "z", "replica"]).sort_index()
    for c in cols:
        out[c] = np.stack([np.stack([piv.loc[(p, z), c].values for z in z_grid]) for p in politicas])
    return out


def _ventaja(inv, met, i_a, i_b, n_grid=25):
    """Diferencia media (a − b) de `met` a igual inventario. inv, met: (P, Z) de medias."""
    lo = max(inv[i_a].min(), inv[i_b].min())
    hi = min(inv[i_a].max(), inv[i_b].max())
    if hi <= lo:
        return np.nan
    g = np.linspace(lo, hi, n_grid)
    oa, ob = np.argsort(inv[i_a]), np.argsort(inv[i_b])   # np.interp exige x creciente
    fa = np.interp(g, inv[i_a][oa], met[i_a][oa])
    fb = np.interp(g, inv[i_b][ob], met[i_b][ob])
    return float(np.mean(fa - fb))


def ventaja_igual_inventario(c: dict, metrica: str, i_a: int, i_b: int, B: int = 500, semilla: int = 0):
    """Estimación puntual e IC 95 % bootstrap (pareado por réplica) de la ventaja de a sobre b."""
    inv, met = c["inv_prom"], c[metrica]
    R = inv.shape[-1]
    met_ = np.nan_to_num(met, nan=np.nanmean(met))  # csl puede ser NaN si no hubo ciclos
    est = _ventaja(inv.mean(-1), met_.mean(-1), i_a, i_b)
    rng = np.random.default_rng(semilla)
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, R, R)
        boots[b] = _ventaja(inv[..., idx].mean(-1), met_[..., idx].mean(-1), i_a, i_b)
    return est, np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5), boots


def prueba_wilcoxon(dif: pd.Series, alternativa: str) -> dict:
    """Wilcoxon de rangos con signo sobre las diferencias por categoría + tamaño de efecto."""
    d = dif.dropna()
    d = d[d != 0]
    w = wilcoxon(d, alternative=alternativa)
    rangos = pd.Series(np.abs(d)).rank().values
    w_mas, w_menos = rangos[d.values > 0].sum(), rangos[d.values < 0].sum()
    return {"n": len(d), "mediana": float(np.median(dif.dropna())), "media": float(dif.mean()),
            "a_favor": int((d > 0).sum() if alternativa == "greater" else (d < 0).sum()),
            "W": float(w.statistic), "p": float(w.pvalue),
            "r_rank_biserial": float((w_mas - w_menos) / (w_mas + w_menos))}


def holm(p: pd.Series) -> pd.Series:
    """p-valores ajustados por Holm–Bonferroni."""
    orden = p.sort_values()
    m = len(orden)
    aj = np.maximum.accumulate([(m - i) * v for i, v in enumerate(orden.values)])
    return pd.Series(np.minimum(aj, 1), index=orden.index).reindex(p.index)


def objetivo_csl(z):
    """Nivel de servicio por ciclo nominal que implica z (supuesto normal)."""
    return norm.cdf(z)
