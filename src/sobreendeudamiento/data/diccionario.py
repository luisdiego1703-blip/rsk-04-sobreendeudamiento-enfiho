"""Construye raw.diccionario: la decisión, variable por variable.

Cada columna de staging.hogares recibe un veredicto y un motivo.
La selección deja de ser código disperso y pasa a ser un DATO auditable.
"""

import duckdb
import pandas as pd

from sobreendeudamiento.config import CONFIG, ruta

# ---------------------------------------------------------------------------
# SKIP PATTERNS RECUPERADOS
#
# Variables cuyos NULL NO son datos perdidos, sino preguntas condicionales que
# el cuestionario nunca hizo. Se recodifican en staging (madre = no_aplica -> 0).
#
# Mapeo:  nombre_en_staging -> (nombre_original, variable_madre)
# ---------------------------------------------------------------------------
SKIP_PATTERNS: dict[str, tuple[str, str]] = {
    "ahorro_cubre_urgencia":      ("h5_AHORRO_SUFICIENTE_HOGAR",     "h4_INGRESO_SUFICIENTE_HOGAR"),
    "ahorro_meses_cobertura":     ("h6_COBERTURA_AHORRO_MESES",      "h4_INGRESO_SUFICIENTE_HOGAR"),
    "ahorro_medio_entfinanciera": ("h7a_MEDIO_AHORRO_ENTIDADFINAN",  "h4_INGRESO_SUFICIENTE_HOGAR"),
    "ahorro_medio_efectivo":      ("h7b_MEDIO_AHORRO_EFECTIVO",      "h4_INGRESO_SUFICIENTE_HOGAR"),
    "ahorro_medio_familiares":    ("h7c_MEDIO_AHORRO_FAM_CONOCIDOS", "h4_INGRESO_SUFICIENTE_HOGAR"),
    "ahorro_medio_activos":       ("h7d_MEDIO_AHORRO_COMPRAACTIVOS", "h4_INGRESO_SUFICIENTE_HOGAR"),
    "ahorro_medio_otro":          ("h7e_MEDIO_AHORRO_OTROMEDIO",     "h4_INGRESO_SUFICIENTE_HOGAR"),
    "seguro_automovil":           ("v29a_TENENCIA_SEGURO_AUTOMOVIL", "V18LR_TENENCIA_VEHICULOS"),
    "tarjetas_cantidad":          ("p1a_CANTIDAD_TARJETAS_CREDITO",  "PA1_TENENCIA_TARJ_CRED_EF_HOG"),
    "tarjetas_en_uso":            ("p1b_TARJETAS_CREDITO_ENUSO",     "PA1_TENENCIA_TARJ_CRED_EF_HOG"),
    "tarjetas_tipo_pago":         ("p1e_TIPO_PAGO_TARJCRED",         "PA1_TENENCIA_TARJ_CRED_EF_HOG"),
    "tcomercio_tipo_pago":        ("p2e_TIPO_PAGO_CASASCOMERCIO",    "PA2_TENENCIA_TCRED_COMERCIO_HOG"),
    "solicitudes_rechazadas":     ("f2_CANTIDAD_SOLICITUD_RECHA",    "f1_SOLICITUD_PRESTAMO"),
    # --- detectados en la segunda pasada (costaban 1 612 hogares) ---
    "hipoteca_adicional":         ("v44_HIPOTECA_ADICIONAL",         "TENENCIA_VIV_AGRUP"),
    "jefatura_compartida":        ("R4a_JEFATURA_COMPARTIDA",        "MIEMBROS_HOGAR"),
    "uso_app_bancaria":           ("i1c_USO_APPBANCO",               "aa1_TENENCIA_CUENTA_BANCARIA_HOG"),
}

# ---------------------------------------------------------------------------
# ASIGNACIÓN DE DOMINIOS
#
# Se prefiere SIEMPRE la versión de HOGAR (PA*, aa*, *_HOG) sobre la de
# persona: la respuesta es del hogar, y la deuda del cónyuge también pesa.
# Los skip patterns aparecen con su nombre de STAGING (ya recodificados).
# ---------------------------------------------------------------------------
DOMINIOS: dict[str, list[str]] = {
    # --- 1. Sociodemográfico del jefe y composición del hogar ---
    "sociodemografico": [
        "RANGO_EDAD_JEF",
        "NIVEL_INSTRUC_JEF",
        "SITUACION_LABORAL_JEF",
        "SD1_SEXO",
        "SD2_SCONYUGAL",
        "tamano_hogar",                  # ex TAMAÑO_HOGAR (la Ñ rompe pipelines)
        "TIPO_HOGAR",
        "MIEMBROS_HOGAR",
        "jefatura_compartida",          # RECUPERADA
    ],
    # --- 2. Vivienda ---
    "vivienda": [
        "TENENCIA_VIV_AGRUP",
        "V1_TIPO_VIVIENDA",
        "V3_MATERIAL_PAREDES",
        "V4_MATERIAL_TECHO",
        "V6_MATERIAL_PISO",
        "V8_CANTIDAD_CUARTOS_DORMIR",
        "V9_CANTIDAD_APOSENTOS",
        "V11_TENENCIA_AGUA_DENTROVIV",
        "V15_TENENCIA_ELECTRICIDAD",
        "V18LR_TENENCIA_VEHICULOS",
    ],
    # --- 3. Ingresos del hogar (DENOMINADOR: se conserva; ver config.yaml) ---
    "ingresos": [
        "ESTRATO_INGRESO_HOGAR",
        "h3_INGRESO_MINIMO_HOGAR",
        "h4_INGRESO_SUFICIENTE_HOGAR",   # escala ordinal: gradiente 19,6 -> 10,4 %
        "CONDICION_ACTIVIDAD_RECO",
    ],
    # --- 4. Hábitos financieros (incl. el módulo de AHORRO recuperado) ---
    "habitos_financieros": [
        "h1_REGISTRO_INGRESOS_GASTOS",
        "f1_SOLICITUD_PRESTAMO",
        "ahorro_cubre_urgencia",         # RECUPERADA: parte h4=4 en 18,2% vs 8,6%
        "ahorro_meses_cobertura",        # RECUPERADA: gradiente 15,4 -> 6,5%
        "ahorro_medio_entfinanciera",    # RECUPERADA
        "ahorro_medio_efectivo",         # RECUPERADA
        "ahorro_medio_familiares",       # RECUPERADA
        "ahorro_medio_activos",          # RECUPERADA
        "ahorro_medio_otro",             # RECUPERADA
        "h8a_FORMAPAGO_MENOS10MIL",
        "h8b_FORMAPAGO_MAS10MIL",
        "h8d_FORMAPAGO_SERVICIOSPUBLICOS",
    ],
    # --- 5. Productos crediticios (NIVEL HOGAR) ---
    # NO son leakage: dicen QUÉ productos tiene, no CUÁNTO debe ni cuánto paga.
    "productos_crediticios": [
        "PA1_TENENCIA_TARJ_CRED_EF_HOG",
        "PA2_TENENCIA_TCRED_COMERCIO_HOG",
        "PA3_TENEN_CRED_PRENDA_VEHIC_HOG",
        "PA4_TENENCIA_CRED_EDUCACION_HOG",
        "PA7_TENENCIA_PRESPERSONAL_EF_HOG",
        "PA8_TENENCIA_CRED_CASACOMERC_HOG",
        "PA9_TENENCIA_PLAN_CELULAR_HOG",
        "PA10_TENENCIA_CRED_CASAPREST_HOG",
        "PA11_TENENCIA_CRED_CASASEMP_HOG",
        "PA12_TENENCIA_PREST_FAMILIAR_HOG",
        "PA13_TENENCIA_PREST_PRESTAM_HOG",
        "PA14_TENENCIA_FIADO_LOCAL_HOG",
        "tarjetas_cantidad",             # RECUPERADA
        "tarjetas_en_uso",               # RECUPERADA
        "tarjetas_tipo_pago",            # RECUPERADA
        "tcomercio_tipo_pago",           # RECUPERADA
        "solicitudes_rechazadas",        # RECUPERADA
        "hipoteca_adicional",           # RECUPERADA
        "v46_TENENCIA_PROPIEDADES",
    ],
    # --- 6. Activos financieros (NIVEL HOGAR: aa*) ---
    "activos_financieros": [
        "aa1_TENENCIA_CUENTA_BANCARIA_HOG",
        "aa2_TENENCIA_CERTIFICADOS_HOG",
        "aa3_TENENCIA_FONDOS_INVER_HOG",
        "aa4_TENENCIA_ACCIONES_HOG",
        "aa5_TENENCIA_PENSION_VOLUNT_HOG",
        "aa6_TENENCIA_DINERO_PRESTADO_HOG",
        "aa7_TENENC_OTROACTIVOFINANC_HOG",
        "uso_app_bancaria",             # RECUPERADA
    ],
    # --- 7. Seguros voluntarios ---
    "seguros": [
        "seguro_automovil",              # RECUPERADA
        "v29b_TENENCIA_SEGURO_MEDICO",
        "v29c_TENENCIA_SEGURO_TARJ_PREST",
        "v29d_TENENCIA_SEGURO_SINIESTRO",
        "v29e_TENENCIA_SEGURO_VIAJE",
        "v29f_TENENCIA_SEGURO_VIDA",
    ],
    # --- 8. Transferencias y pensiones ---
    "transferencias": [
        "e1a1_PENSION_CONTRIBUTIVO",
        "e1a2_PENSION_NOCONTRIBUTIVO",
        "e1a3_PENSION_ALIMENTICIA",
        "e1a4_BECAS_IMAS",
        "e1a5_REMESAS",
        "e1a6_AYUDAS_FAMILIARES",
    ],
}

VAR_A_DOMINIO: dict[str, str] = {v: d for d, vs in DOMINIOS.items() for v in vs}
PREDICTORAS: list[str] = [v for vs in DOMINIOS.values() for v in vs]


def _es_leakage(var: str) -> str | None:
    v = var.upper()
    for patron in CONFIG["leakage"]["patrones_prohibidos"]:
        if patron.upper() in v:
            return patron
    return None


def construir() -> pd.DataFrame:
    """Un veredicto para cada columna de staging.hogares."""
    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    try:
        cols = [r[0] for r in con.execute("DESCRIBE staging.hogares").fetchall()]

        exprs_f = ",\n".join(
            f'  1 - (count("{c}")::DOUBLE / count(*)) AS "{c}"' for c in cols
        )
        faltantes = con.execute(f"SELECT\n{exprs_f}\nFROM staging.hogares").df().iloc[0]

        exprs_d = ",\n".join(f'  count(DISTINCT "{c}") AS "{c}"' for c in cols)
        distintos = con.execute(f"SELECT\n{exprs_d}\nFROM staging.hogares").df().iloc[0]

        etiquetas = (
            con.execute("SELECT variable, etiqueta FROM raw.metadatos")
            .df().set_index("variable")["etiqueta"].to_dict()
        )
    finally:
        con.close()

    ids = set(CONFIG["leakage"]["identificadores"])
    disenno = set(CONFIG["leakage"]["diseno_muestral"])
    max_falt = CONFIG["leakage"]["max_prop_faltantes"]

    # Los originales de los skip patterns quedan obsoletos: los reemplaza
    # su versión recodificada.
    originales_skip = {orig for orig, _ in SKIP_PATTERNS.values()}

    filas = []
    for c in cols:
        falt = float(faltantes[c])
        n_dist = int(distintos[c])

        if c in ("nivel_endeudamiento", "nivel_endeudamiento_5cat"):
            veredicto, motivo = "respuesta", "Variable respuesta"
        elif c in ids:
            veredicto, motivo = "excluida", "Identificador"
        elif c in disenno:
            veredicto, motivo = "diseno_muestral", "Diseño muestral (uso: EDA ponderado)"
        elif (pat := _es_leakage(c)) is not None:
            veredicto, motivo = "leakage", f"Leakage: coincide con '{pat}'"
        elif c in originales_skip:
            veredicto = "excluida"
            motivo = "Reemplazada por su versión recodificada (skip pattern)"
        elif c in SKIP_PATTERNS:
            orig, madre = SKIP_PATTERNS[c]
            veredicto = "predictora"
            motivo = f"RECUPERADA: skip pattern de {orig} (madre: {madre})"
        elif c in VAR_A_DOMINIO and falt > max_falt:
            veredicto = "excluida"
            motivo = f"Faltantes {falt:.0%} > {max_falt:.0%} (era candidata)"
        elif c in VAR_A_DOMINIO and n_dist <= 1:
            veredicto, motivo = "excluida", "Varianza nula (era candidata)"
        elif c in VAR_A_DOMINIO:
            veredicto, motivo = "predictora", "Asignada a dominio"
        else:
            veredicto, motivo = "excluida", "No asignada a ningún dominio"

        filas.append({
            "variable": c,
            "etiqueta": etiquetas.get(c, ""),
            "dominio": VAR_A_DOMINIO.get(c),
            "veredicto": veredicto,
            "motivo": motivo,
            "prop_faltantes": round(falt, 4),
            "n_valores_distintos": n_dist,
        })

    return pd.DataFrame(filas)


def main() -> None:
    print("=" * 70)
    print("DICCIONARIO DE VARIABLES  —  la decisión, variable por variable")
    print("=" * 70)

    dicc = construir()

    con = duckdb.connect(str(ruta("warehouse")))
    con.execute("CREATE OR REPLACE TABLE raw.diccionario AS SELECT * FROM dicc")
    con.close()

    print("\n--- Veredicto ---")
    print(dicc["veredicto"].value_counts().to_string())

    pred = dicc[dicc.veredicto == "predictora"]
    print(f"\n--- Predictoras por dominio (total: {len(pred)}) ---")
    print(pred.groupby("dominio").size().sort_values(ascending=False).to_string())

    falta = set(PREDICTORAS) - set(dicc.variable)
    if falta:
        print(f"\n⚠ DECLARADAS PERO INEXISTENTES ({len(falta)}):")
        for f in sorted(falta):
            print("   ", f)
    else:
        print("\n✔ Todas las predictoras declaradas existen en staging.hogares")

    caidas = dicc[dicc.motivo.str.contains("era candidata", na=False)]
    if len(caidas):
        print(f"\n⚠ CANDIDATAS DESCARTADAS ({len(caidas)}):")
        print(caidas[["variable", "motivo"]].to_string(index=False))
    else:
        print("✔ Ninguna candidata cayó por faltantes ni varianza nula")

    rec = dicc[dicc.motivo.str.startswith("RECUPERADA", na=False)]
    print(f"\n--- Skip patterns recuperados ({len(rec)}) ---")
    print(rec[["variable", "dominio"]].to_string(index=False))

    print(f"\n✔ raw.diccionario actualizada ({len(dicc)} filas)")


if __name__ == "__main__":
    main()
