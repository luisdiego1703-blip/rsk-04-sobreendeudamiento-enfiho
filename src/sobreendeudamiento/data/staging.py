"""Ejecuta sql/02_staging/staging_hogares.sql y valida el resultado.

El SQL es la fuente de verdad de la transformación; este módulo solo lo
ejecuta y verifica que el resultado cumple el contrato.
"""

import duckdb

from sobreendeudamiento.config import CONFIG, RAIZ, ruta

SQL_PATH = RAIZ / "sql" / "02_staging" / "staging_hogares.sql"


def ejecutar() -> None:
    con = duckdb.connect(str(ruta("warehouse")))
    try:
        con.execute(SQL_PATH.read_text(encoding="utf-8"))
        print(f"✔ Ejecutado {SQL_PATH.relative_to(RAIZ)}")
    finally:
        con.close()


def verificar() -> None:
    ua = CONFIG["unidad_analisis"]
    resp = CONFIG["respuesta"]

    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    try:
        n = con.execute("SELECT count(*) FROM staging.hogares").fetchone()[0]
        n_hog = con.execute(
            f"SELECT count(DISTINCT {ua['clave_hogar']}) FROM staging.hogares"
        ).fetchone()[0]

        print("\n--- Colapso persona -> hogar ---")
        print(f"  Filas          : {n:,}   (esperado {ua['n_esperado_hogares']:,})")
        print(f"  Hogares únicos : {n_hog:,}")
        assert n == ua["n_esperado_hogares"], "El colapso no dio el nº de hogares esperado"
        assert n == n_hog, "Hay hogares duplicados: la guardia QUALIFY falló"

        print("\n--- Variable respuesta binaria ---")
        print(con.execute("""
            SELECT
                nivel_endeudamiento              AS nivel,
                count(*)                         AS n,
                round(100.0 * count(*) / sum(count(*)) OVER (), 1) AS pct
            FROM staging.hogares
            GROUP BY 1 ORDER BY 2 DESC
        """).df().to_string(index=False))

        prev = con.execute(f"""
            SELECT avg(CASE WHEN nivel_endeudamiento = '{resp['clase_positiva']}'
                            THEN 1.0 ELSE 0.0 END)
            FROM staging.hogares
        """).fetchone()[0]
        print(f"\n  Prevalencia de la clase de interés: {prev:.1%}")
        assert 0.13 < prev < 0.16, "La prevalencia se salió del rango esperado (~14,5%)"

        print("\n--- Recodificación de skip patterns: antes vs. después ---")
        print(con.execute("""
            SELECT 'ahorro_cubre_urgencia'   AS variable,
                   count(h5_AHORRO_SUFICIENTE_HOGAR)  AS antes_no_nulos,
                   count(ahorro_cubre_urgencia)       AS despues_no_nulos,
                   count(*) - count(ahorro_cubre_urgencia) AS nulls_genuinos
            FROM staging.hogares
            UNION ALL
            SELECT 'ahorro_meses_cobertura',
                   count(h6_COBERTURA_AHORRO_MESES),
                   count(ahorro_meses_cobertura),
                   count(*) - count(ahorro_meses_cobertura)
            FROM staging.hogares
            UNION ALL
            SELECT 'tarjetas_cantidad',
                   count(p1a_CANTIDAD_TARJETAS_CREDITO),
                   count(tarjetas_cantidad),
                   count(*) - count(tarjetas_cantidad)
            FROM staging.hogares
            UNION ALL
            SELECT 'seguro_automovil',
                   count(v29a_TENENCIA_SEGURO_AUTOMOVIL),
                   count(seguro_automovil),
                   count(*) - count(seguro_automovil)
            FROM staging.hogares
            UNION ALL
            SELECT 'solicitudes_rechazadas',
                   count(f2_CANTIDAD_SOLICITUD_RECHA),
                   count(solicitudes_rechazadas),
                   count(*) - count(solicitudes_rechazadas)
            FROM staging.hogares
            ORDER BY 1
        """).df().to_string(index=False))

        print("\n--- La pregunta canónica de financial fragility, recuperada ---")
        print(con.execute("""
            SELECT
                CASE ahorro_cubre_urgencia
                    WHEN 0 THEN 'NO puede cubrir una urgencia'
                    WHEN 1 THEN 'SÍ puede cubrir una urgencia'
                    ELSE 'sin dato'
                END                                                AS colchon_ahorro,
                count(*)                                           AS n_hogares,
                sum(CASE WHEN nivel_endeudamiento = 'Sobreendeudamiento'
                         THEN 1 ELSE 0 END)                        AS n_sobreendeudados,
                round(100.0 * avg(CASE WHEN nivel_endeudamiento = 'Sobreendeudamiento'
                                       THEN 1.0 ELSE 0.0 END), 1)  AS tasa_pct
            FROM staging.hogares
            GROUP BY 1 ORDER BY 2 DESC
        """).df().to_string(index=False))

        print("\n  ✔ staging.hogares validada")
    finally:
        con.close()


def main() -> None:
    print("=" * 66)
    print("STAGING  —  colapso persona->hogar, skip patterns, respuesta binaria")
    print("=" * 66)
    ejecutar()
    verificar()


if __name__ == "__main__":
    main()
