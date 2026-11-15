"""Estilo gráfico común del proyecto (matplotlib).

Reglas: una sola escala por eje (nunca doble eje), colores categóricos en orden fijo,
secuencial = un solo tono (azul), divergente = azul <-> rojo con gris al centro,
grilla en línea fina sólida y recesiva, texto en tinta neutra (no del color de la serie).
"""

from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt

from olist_rop.config import FIGURES_DIR

# Paleta categórica validada (orden fijo; no reciclar colores más allá de 8)
PALETA = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
AZUL, NARANJA, AQUA = PALETA[0], PALETA[1], PALETA[2]
GRIS = "#898781"          # tinta atenuada / series de contexto
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
SUPERFICIE = "#fcfcfb"
GRILLA = "#e1e0d9"
EJE = "#c3c2b7"

SECUENCIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("olist_seq", SECUENCIAL)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "olist_div", ["#184f95", "#6da7ec", "#f0efec", "#ef8f8e", "#a8282a"])


def aplicar_estilo():
    rcParams.update({
        "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.edgecolor": EJE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRILLA, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlecolor": TINTA,
        "axes.titlelocation": "left", "axes.labelcolor": TINTA_2, "axes.labelsize": 9.5,
        "xtick.color": GRIS, "ytick.color": GRIS, "xtick.labelcolor": TINTA_2,
        "ytick.labelcolor": TINTA_2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "text.color": TINTA, "legend.frameon": False, "legend.fontsize": 8.5,
        "axes.prop_cycle": plt.cycler(color=PALETA),
        "lines.linewidth": 2, "lines.markersize": 5,
        "patch.linewidth": 0, "figure.dpi": 100,
        "figure.titlesize": 13, "figure.titleweight": "semibold",
    })


def guardar(fig, nombre: str):
    """Guarda la figura en reports/figures/<nombre>.png."""
    fig.savefig(FIGURES_DIR / f"{nombre}.png", dpi=130, bbox_inches="tight")


def nota(ax, texto: str):
    """Nota pequeña en tinta secundaria entre el título y el área del gráfico."""
    ax.set_title(ax.get_title(loc="left"), loc="left", pad=18)
    ax.text(0, 1.015, texto, transform=ax.transAxes, fontsize=8.5, color=TINTA_2, va="bottom")


def eje_log_simple(ax, eje: str = "x"):
    """Escala log con etiquetas legibles (10, 100, 1,000 en vez de 10^1, 10^2...)."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    a = ax.xaxis if eje == "x" else ax.yaxis
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    a.set_minor_formatter(NullFormatter())
