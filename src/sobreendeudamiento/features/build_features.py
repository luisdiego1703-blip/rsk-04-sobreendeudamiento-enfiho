"""Pipeline de preprocesamiento sin leakage.

PRINCIPIO CENTRAL
-----------------
Todo el preprocesamiento vive dentro de un objeto `Pipeline`. Cuando la
validación cruzada parte los datos, el pipeline se REAJUSTA en cada fold:
la mediana de imputación, la media del escalado y las categorías del encoder
se calculan SOLO con el train de ese fold.

Imputar o escalar antes de partir train/test es leakage: no lanza error, no
rompe nada, y produce un resultado optimista que no se replica.
"""

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from sobreendeudamiento.config import CONFIG, ruta

RESPUESTA = "nivel_endeudamiento"
NO_PREDICTORAS = {RESPUESTA, "nivel_endeudamiento_5cat", "factor_exp"}

# ---------------------------------------------------------------------------
# VARIABLES NOMINALES
#
# Vienen de SPSS como números, pero el número es un CÓDIGO, no una cantidad.
# V3_MATERIAL_PAREDES = 3 no es "el triple" de = 1. Tratarlas como numéricas
# le impondría al modelo un orden que no existe.
#
# Hay que declararlas a mano: ningún criterio automático distingue un código
# de material de una cantidad de cuartos.
# ---------------------------------------------------------------------------
NOMINALES: list[str] = [
    "tipo_hogar",
    "sd2_sconyugal",  # estado conyugal
    "situacion_laboral_jef",
    "condicion_actividad_reco",
    "tenencia_viv_agrup",  # propia / a plazos / alquilada
    "v1_tipo_vivienda",
    "v3_material_paredes",
    "v4_material_techo",
    "v6_material_piso",
    "tarjetas_tipo_pago",  # completo / mínimo / parcial / no aplica
    "tcomercio_tipo_pago",
    "h8a_formapago_menos10mil",
    "h8b_formapago_mas10mil",
    "h8d_formapago_serviciospublicos",
]

# ---------------------------------------------------------------------------
# ORDINALES
#
# Tienen orden real: mayor valor = más de algo. Se tratan como numéricas
# porque la distancia entre niveles es informativa.
# ---------------------------------------------------------------------------
ORDINALES: list[str] = [
    "rango_edad_jef",
    "nivel_instruc_jef",
    "h4_ingreso_suficiente_hogar",  # 1=grandes dificultades ... 4=pueden ahorrar
    "estrato_ingreso_hogar",
    "tamano_hogar",
    "ahorro_meses_cobertura",
]


def cargar_datos() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Devuelve (X, y, pesos) desde el mart.

    y = 1 para la clase de interés (Sobreendeudamiento).
    Los pesos muestrales se devuelven aparte: sirven para DESCRIBIR la
    población, nunca como predictora.
    """
    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    try:
        df = con.execute("SELECT * FROM mart.hogares_analitica").df()
    finally:
        con.close()

    positiva = CONFIG["respuesta"]["clase_positiva"]
    y = (df[RESPUESTA] == positiva).astype(int)
    pesos = df["factor_exp"]
    X = df.drop(columns=list(NO_PREDICTORAS))

    return X, y, pesos


def clasificar_columnas(X: pd.DataFrame) -> dict[str, list[str]]:
    """Reparte las columnas en nominales, numéricas y binarias."""
    nominales = [c for c in NOMINALES if c in X.columns]

    binarias = [c for c in X.columns if c not in nominales and X[c].dropna().nunique() <= 2]

    numericas = [c for c in X.columns if c not in nominales and c not in binarias]

    return {"nominales": nominales, "numericas": numericas, "binarias": binarias}


def construir_preprocesador(X: pd.DataFrame, verbose: bool = True) -> ColumnTransformer:
    """Arma el ColumnTransformer.

    Tres ramas, cada una con su propio tratamiento:

      nominales -> imputar por moda      -> one-hot
      numericas -> imputar por mediana*  -> escalar
      binarias  -> imputar por moda*

    (*) con add_indicator=True: crea una columna extra que marca los valores
        imputados. Si NO RESPONDER correlaciona con la respuesta -- muy
        plausible en preguntas sobre deuda -- el modelo puede usar esa señal.
    """
    grupos = clasificar_columnas(X)

    if verbose:
        print(f"  Nominales (one-hot) : {len(grupos['nominales'])}")
        print(f"  Numéricas (escalar) : {len(grupos['numericas'])}")
        print(f"  Binarias (tal cual) : {len(grupos['binarias'])}")

    rama_nominal = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="most_frequent")),
            # handle_unknown='ignore': si el test trae una categoría que el train
            # no vio, se codifica como ceros en vez de reventar.
            # drop='if_binary': evita colinealidad perfecta en las de dos niveles.
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
            ),
        ]
    )

    rama_numerica = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
            # RobustScaler usa mediana e IQR: inmune a los montos atípicos en
            # colones (ingreso mínimo) que hacen desbordar el producto matricial.
            ("escalar", RobustScaler()),
        ]
    )

    rama_binaria = Pipeline(
        [
            ("imputar", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("nom", rama_nominal, grupos["nominales"]),
            ("num", rama_numerica, grupos["numericas"]),
            ("bin", rama_binaria, grupos["binarias"]),
        ],
        remainder="drop",  # nada entra sin declararse: cero sorpresas
        verbose_feature_names_out=False,
    )


def main() -> None:
    print("=" * 70)
    print("PREPROCESADOR  —  imputación por fold, sin leakage")
    print("=" * 70)

    X, y, pesos = cargar_datos()
    print(f"\nX: {X.shape[0]:,} hogares × {X.shape[1]} predictoras")
    print(f"y: {y.mean():.1%} sobreendeudamiento\n")

    prep = construir_preprocesador(X)

    # Ajuste de prueba SOBRE TODA la muestra: solo para inspeccionar la
    # forma de salida. En el modelado real esto ocurre DENTRO de cada fold.
    Xt = prep.fit_transform(X)
    nombres = prep.get_feature_names_out()

    print(f"\n  Entrada : {X.shape[1]} columnas")
    print(f"  Salida  : {Xt.shape[1]} columnas (tras one-hot + indicadores)")

    indicadores = [n for n in nombres if "missingindicator" in n.lower()]
    print(f"  Indicadores de faltante creados: {len(indicadores)}")
    for i in indicadores:
        print("   ", i)

    assert not np.isnan(Xt).any(), "Quedaron NaN tras el preprocesamiento"
    print("\n  ✔ Sin NaN en la matriz de salida")
    print("  ✔ Preprocesador listo")


if __name__ == "__main__":
    main()
