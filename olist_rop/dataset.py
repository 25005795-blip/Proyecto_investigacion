"""Carga de los 9 datasets crudos de Olist (data/raw) con tipos de fecha correctos.

Uso desde notebooks:
    from olist_rop.dataset import load_olist
    dfs = load_olist()          # dict nombre -> DataFrame
    dfs["orders"].head()

Uso desde consola (genera un resumen en data/interim):
    python -m olist_rop.dataset
"""

from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from olist_rop.config import INTERIM_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()

# nombre corto -> (archivo, columnas de fecha)
OLIST_FILES: dict[str, tuple[str, list[str]]] = {
    "orders": (
        "olist_orders_dataset.csv",
        [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    ),
    "order_items": ("olist_order_items_dataset.csv", ["shipping_limit_date"]),
    "order_payments": ("olist_order_payments_dataset.csv", []),
    "order_reviews": (
        "olist_order_reviews_dataset.csv",
        ["review_creation_date", "review_answer_timestamp"],
    ),
    "customers": ("olist_customers_dataset.csv", []),
    "sellers": ("olist_sellers_dataset.csv", []),
    "products": ("olist_products_dataset.csv", []),
    "category_translation": ("product_category_name_translation.csv", []),
    "geolocation": ("olist_geolocation_dataset.csv", []),
}

# Los códigos postales se leen como texto para conservar ceros a la izquierda.
_STR_COLS = {
    "customer_zip_code_prefix": str,
    "seller_zip_code_prefix": str,
    "geolocation_zip_code_prefix": str,
}


def load_table(name: str, raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Lee una tabla de Olist por su nombre corto (ver OLIST_FILES)."""
    file, dates = OLIST_FILES[name]
    df = pd.read_csv(raw_dir / file, parse_dates=dates or False, dtype=_STR_COLS)
    if name in {"customers", "sellers", "geolocation"}:
        for c in df.columns:
            if c.endswith("zip_code_prefix"):
                df[c] = df[c].str.zfill(5)
    return df


def load_olist(raw_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Lee los 9 datasets de Olist y los devuelve en un diccionario."""
    dfs = {name: load_table(name, raw_dir) for name in OLIST_FILES}
    for name, df in dfs.items():
        logger.info(f"{name:<22} {df.shape[0]:>9,} filas x {df.shape[1]:>2} columnas")
    return dfs


def summarize(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Resumen por tabla: filas, columnas, nulos, duplicados y memoria."""
    rows = []
    for name, df in dfs.items():
        rows.append(
            {
                "tabla": name,
                "filas": len(df),
                "columnas": df.shape[1],
                "celdas_nulas": int(df.isna().sum().sum()),
                "pct_nulos": round(100 * df.isna().mean().mean(), 2),
                "filas_duplicadas": int(df.duplicated().sum()),
                "memoria_MB": round(df.memory_usage(deep=True).sum() / 1e6, 1),
            }
        )
    return pd.DataFrame(rows)


@app.command()
def main(output_path: Path = INTERIM_DATA_DIR / "resumen_tablas_raw.csv"):
    dfs = load_olist()
    summarize(dfs).to_csv(output_path, index=False)
    logger.success(f"Resumen guardado en {output_path}")


if __name__ == "__main__":
    app()
