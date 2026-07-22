"""Ingesta de la ENFIHO 2022: .sav (SPSS) -> Parquet -> DuckDB (esquema `raw`).

REGLA DE ESTA CAPA: cero decisiones analíticas.
No se filtra, no se recodifica, no se selecciona. Solo cambia el formato.
Las 6 928 filas y las 584 columnas entran y salen intactas.
"""

from pathlib import Path

import duckdb
import pandas as pd
import pyreadstat

from sobreendeudamiento.config import CONFIG, RAIZ, ruta


def leer_sav() -> tuple[pd.DataFrame, object]:
    """Lee el .sav original y devuelve (datos, metadatos) por separado.

    pyreadstat NO produce tipos híbridos como el `haven_labelled` de R:
    `df` es pandas puro y las etiquetas viven en `meta`. Sin `zap_labels`.
    """
    ruta_sav = ruta("raw")
    print(f"Leyendo {ruta_sav.name} ...")
    df, meta = pyreadstat.read_sav(str(ruta_sav))
    print(f"  -> {df.shape[0]:,} filas x {df.shape[1]:,} columnas")
    return df, meta


def extraer_metadatos(meta) -> pd.DataFrame:
    """Convierte los metadatos de SPSS en una tabla consultable.

    Una fila por variable, con su etiqueta y sus etiquetas de valor.
    En R esto se descartaba con `zap_labels`; aquí es un activo:
    lo usaremos para etiquetar ejes de gráficos y variables en SHAP.
    """
    filas = []
    for var in meta.column_names:
        etiquetas_valor = meta.variable_value_labels.get(var, {})
        filas.append(
            {
                "variable": var,
                "etiqueta": meta.column_names_to_labels.get(var, ""),
                "tipo_spss": meta.original_variable_types.get(var, ""),
                "n_etiquetas_valor": len(etiquetas_valor),
                # DuckDB no tiene tipo dict: serializamos a texto
                "etiquetas_valor": str(etiquetas_valor) if etiquetas_valor else None,
            }
        )
    return pd.DataFrame(filas)


def a_parquet(df: pd.DataFrame, meta_df: pd.DataFrame) -> tuple[Path, Path]:
    """Persiste datos y metadatos en Parquet (columnar, tipado, comprimido)."""
    destino = ruta("interim")
    destino.mkdir(parents=True, exist_ok=True)

    p_datos = destino / "enfiho_raw.parquet"
    p_meta = destino / "enfiho_metadatos.parquet"

    df.to_parquet(p_datos, engine="pyarrow", compression="snappy", index=False)
    meta_df.to_parquet(p_meta, engine="pyarrow", compression="snappy", index=False)

    mb_sav = ruta("raw").stat().st_size / 1e6
    mb_pq = p_datos.stat().st_size / 1e6
    print(f"  .sav: {mb_sav:6.1f} MB")
    print(f"  .parquet: {mb_pq:6.1f} MB  ({mb_sav / mb_pq:.1f}x más compacto)")

    return p_datos, p_meta


def a_duckdb(p_datos: Path, p_meta: Path) -> None:
    """Carga los Parquet al warehouse, en el esquema `raw`.

    Arquitectura por capas:  raw -> staging -> mart
    Esta capa es inmutable: la fuente de verdad contra la cual auditar todo.
    """
    p_db = ruta("warehouse")
    p_db.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(p_db))
    try:
        con.execute("CREATE SCHEMA IF NOT EXISTS raw")

        # read_parquet() de DuckDB lee el archivo directamente, sin pasar por pandas
        con.execute(f"""
            CREATE OR REPLACE TABLE raw.enfiho AS
            SELECT * FROM read_parquet('{p_datos}')
        """)
        con.execute(f"""
            CREATE OR REPLACE TABLE raw.metadatos AS
            SELECT * FROM read_parquet('{p_meta}')
        """)

        n_filas = con.execute("SELECT count(*) FROM raw.enfiho").fetchone()[0]
        n_cols = len(con.execute("DESCRIBE raw.enfiho").fetchall())
        n_meta = con.execute("SELECT count(*) FROM raw.metadatos").fetchone()[0]

        print(f"  raw.enfiho    : {n_filas:,} filas x {n_cols:,} columnas")
        print(f"  raw.metadatos : {n_meta:,} variables documentadas")
    finally:
        con.close()   # cerrar SIEMPRE, aunque algo falle


def verificar() -> None:
    """Chequeos de integridad contra lo declarado en el contrato."""
    ua = CONFIG["unidad_analisis"]

    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    try:
        n_personas = con.execute("SELECT count(*) FROM raw.enfiho").fetchone()[0]
        n_hogares = con.execute(
            f"SELECT count(DISTINCT {ua['clave_hogar']}) FROM raw.enfiho"
        ).fetchone()[0]

        print("\n--- Verificación contra el contrato ---")
        print(f"  Personas : {n_personas:,}  (esperado {ua['n_esperado_personas']:,})")
        print(f"  Hogares  : {n_hogares:,}  (esperado {ua['n_esperado_hogares']:,})")
        print(f"  Personas/hogar: {n_personas / n_hogares:.2f}")

        assert n_personas == ua["n_esperado_personas"], "Nº de personas no coincide"
        assert n_hogares == ua["n_esperado_hogares"], "Nº de hogares no coincide"
        print("  ✔ Integridad confirmada")
    finally:
        con.close()


def main() -> None:
    print("=" * 62)
    print("INGESTA ENFIHO 2022  —  .sav -> Parquet -> DuckDB (raw)")
    print("=" * 62)

    df, meta = leer_sav()
    meta_df = extraer_metadatos(meta)
    p_datos, p_meta = a_parquet(df, meta_df)
    a_duckdb(p_datos, p_meta)
    verificar()

    print(f"\nWarehouse: {ruta('warehouse').relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
