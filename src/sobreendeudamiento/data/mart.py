"""Construye mart.hogares_analitica: la base que consume el modelo.

DOS PRINCIPIOS:

  1. Solo las predictoras aprobadas + la respuesta. El leakage deja de ser un
     error posible y pasa a ser un IMPOSIBLE ESTRUCTURAL: la columna no existe.

  2. NO SE BORRAN FILAS. Eliminar los casos incompletos (complete-case analysis)
     costaba el 59% de la muestra y SESGABA la prevalencia (14,5% -> 16,2%).
     Los faltantes genuinos se conservan como NULL y se imputan DENTRO del
     pipeline de scikit-learn, ajustando el imputador solo con el fold de
     entrenamiento (imputar antes de partir train/test es LEAKAGE).
"""

import duckdb
import pandas as pd

from sobreendeudamiento.config import CONFIG, RAIZ, ruta
from sobreendeudamiento.data.diccionario import PREDICTORAS, VAR_A_DOMINIO

RESPUESTA = "nivel_endeudamiento"


def _snake(nombre: str) -> str:
    """Minúsculas, sin eñes ni tildes. Terminan en gráficos SHAP: importan."""
    tabla = str.maketrans("ÁÉÍÓÚÑáéíóúñ", "AEIOUNaeioun")
    return nombre.translate(tabla).lower()


def construir() -> None:
    con = duckdb.connect(str(ruta("warehouse")))
    try:
        cols = ",\n            ".join(f'"{v}" AS {_snake(v)}' for v in PREDICTORAS)

        con.execute(f"""
            CREATE SCHEMA IF NOT EXISTS mart;

            CREATE OR REPLACE TABLE mart.hogares_analitica AS
            SELECT
            {cols},
            {RESPUESTA},
            nivel_endeudamiento_5cat,      -- trazabilidad / análisis de sensibilidad
            FACTOR_EXP AS factor_exp       -- EDA ponderado (NUNCA predictora)
            FROM staging.hogares
            WHERE {RESPUESTA} IS NOT NULL; -- sin respuesta no hay caso
        """)
    finally:
        con.close()


def verificar() -> None:
    resp = CONFIG["respuesta"]
    patrones = CONFIG["leakage"]["patrones_prohibidos"]

    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    try:
        cols = [r[0] for r in con.execute("DESCRIBE mart.hogares_analitica").fetchall()]
        n = con.execute("SELECT count(*) FROM mart.hogares_analitica").fetchone()[0]

        no_pred = {RESPUESTA, "nivel_endeudamiento_5cat", "factor_exp"}
        preds = [c for c in cols if c not in no_pred]

        print("\n--- Base analítica final ---")
        print(f"  Hogares     : {n:,}")
        print(f"  Predictoras : {len(preds)}")

        # ==== TEST DE LEAKAGE: si dispara, el pipeline SE DETIENE ====
        print("\n--- Test de leakage ---")
        viol = [c for c in preds if any(p.upper() in c.upper() for p in patrones)]
        if viol:
            raise AssertionError(f"LEAKAGE EN EL MART: {viol}")
        print("  ✔ Ninguna variable prohibida presente")

        # ==== Faltantes genuinos que quedan (se imputan en el pipeline) ====
        print("\n--- Faltantes genuinos (se imputarán DENTRO del pipeline) ---")
        exprs = ", ".join(
            f"sum(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END) AS {c}" for c in preds
        )
        nulls = con.execute(f"SELECT {exprs} FROM mart.hogares_analitica").df().iloc[0]
        nulls = nulls[nulls > 0].sort_values(ascending=False).astype(int)
        if len(nulls):
            tabla = pd.DataFrame({
                "n_faltantes": nulls,
                "pct": (100 * nulls / n).round(1),
            })
            print(tabla.to_string())
            filas_afectadas = con.execute(f"""
                SELECT count(*) FROM mart.hogares_analitica
                WHERE {" OR ".join(f"{c} IS NULL" for c in preds)}
            """).fetchone()[0]
            print(f"\n  Variables con faltantes : {len(nulls)} de {len(preds)}")
            print(f"  Filas afectadas         : {filas_afectadas:,} ({filas_afectadas/n:.1%})")
            print("  -> NO se borran. Se imputan por fold, con indicador de faltante.")
        else:
            print("  (ninguno)")

        # ==== Respuesta ====
        print("\n--- Variable respuesta ---")
        print(con.execute(f"""
            SELECT {RESPUESTA} AS nivel, count(*) AS n,
                   round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
            FROM mart.hogares_analitica GROUP BY 1 ORDER BY 2 DESC
        """).df().to_string(index=False))

        prev = con.execute(f"""
            SELECT avg(CASE WHEN {RESPUESTA} = '{resp['clase_positiva']}'
                            THEN 1.0 ELSE 0.0 END)
            FROM mart.hogares_analitica
        """).fetchone()[0]
        assert 0.13 < prev < 0.16, f"Prevalencia fuera de rango: {prev:.1%}"

        # ==== Comparación con el artículo ====
        print("\n--- Python vs. artículo original (R) ---")
        print(pd.DataFrame({
            "":           ["Hogares", "Predictoras", "% Sobreendeudamiento"],
            "Artículo R": ["2 310", "67", "14,5 %"],
            "Python":     [f"{n:,}".replace(",", " "), str(len(preds)), f"{prev:.1%}"],
        }).to_string(index=False))

        print("\n--- Predictoras por dominio ---")
        inv = {_snake(v): d for v, d in VAR_A_DOMINIO.items()}
        print(pd.Series([inv.get(p, "?") for p in preds]).value_counts().to_string())

        print("\n  ✔ mart.hogares_analitica validada")
    finally:
        con.close()


def exportar() -> None:
    destino = ruta("processed")
    destino.mkdir(parents=True, exist_ok=True)
    p = destino / "hogares_analitica.parquet"

    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    try:
        con.execute(f"COPY mart.hogares_analitica TO '{p}' (FORMAT PARQUET)")
    finally:
        con.close()

    print(f"\n  Exportado: {p.relative_to(RAIZ)}  ({p.stat().st_size / 1e3:.0f} KB)")


def main() -> None:
    print("=" * 70)
    print("MART  —  base analítica final")
    print("=" * 70)
    construir()
    verificar()
    exportar()


if __name__ == "__main__":
    main()
