"""Regenera las figuras del informe final como PNG en reports/figures/.

Lee resultados ya calculados (checkpoints, mart) y produce solo las figuras
que la bitácora incrusta. No re-entrena nada.
"""

import warnings
from pathlib import Path

import duckdb
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from sobreendeudamiento.config import CONFIG, RAIZ, ruta
from sobreendeudamiento.features.build_features import cargar_datos, construir_preprocesador
from sobreendeudamiento.models.evaluate import costo_normalizado, particion_holdout
from sobreendeudamiento.viz.style import (
    COLOR_CLASE,
    COLORES,
    aplicar_estilo,
    etiquetar_barras,
    formato_miles,
    fuente_inec,
    guardar,
    titulo,
)

aplicar_estilo()
SEM = CONFIG["proyecto"]["semilla"]
FIG = ruta("figuras")


def fig_distribucion():
    con = duckdb.connect(str(ruta("warehouse")), read_only=True)
    d = con.execute("""
        SELECT nivel_endeudamiento AS nivel, count(*) AS n
        FROM mart.hogares_analitica GROUP BY 1 ORDER BY 2 DESC
    """).df()
    con.close()

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.bar(d["nivel"], d["n"], color=[COLOR_CLASE[n] for n in d["nivel"]], width=0.62)
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    titulo(
        ax,
        "Costa Rica: hogares según nivel de endeudamiento",
        "ENFIHO 2022 · n = 2 321 · umbral del 30 % de carga financiera",
    )
    ax.set_ylabel("Hogares")
    formato_miles(ax)
    etiquetar_barras(ax)
    ax.set_ylim(0, d["n"].max() * 1.15)
    fuente_inec(fig)
    guardar(fig, "01_distribucion")
    plt.close(fig)


def fig_ranking_modelos():
    ck = RAIZ / "models" / "checkpoints"
    filas = [joblib.load(f) for f in ck.glob("*.joblib")]
    t = pd.DataFrame(filas).sort_values("average_precision").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colores = [COLORES["naranja"] if m == "Logistica" else COLORES["azul"] for m in t["modelo"]]
    ax.barh(t["modelo"], t["average_precision"], color=colores, height=0.72)
    ax.axvline(0.145, color=COLORES["gris"], ls="--", lw=1.2)
    ax.annotate(
        "piso (prevalencia)",
        xy=(0.145, 0.5),
        xytext=(0.16, 0.5),
        fontsize=8.5,
        color=COLORES["texto_suave"],
    )
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    titulo(
        ax,
        "Comparación de 12 modelos por PR-AUC",
        "Validación cruzada 5×10 · la logística (naranja) domina",
    )
    ax.set_xlabel("PR-AUC (average precision)")
    fuente_inec(fig)
    guardar(fig, "02_ranking_modelos")
    plt.close(fig)


def fig_umbral():
    X, y, _ = cargar_datos()
    X_tr, X_te, y_tr, y_te = particion_holdout(X, y)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEM)

    from sobreendeudamiento.models.registry import registro

    modelos = ["Logistica", "SVM", "RandomForest", "BalancedRF", "LightGBM"]
    umbrales = np.linspace(0.01, 0.99, 99)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    cols = [
        COLORES["azul"],
        COLORES["naranja"],
        COLORES["rojo"],
        COLORES["verde"],
        COLORES["azul_oscuro"],
    ]

    for nombre, col in zip(modelos, cols):
        pipe = Pipeline(
            [("prep", construir_preprocesador(X_tr, verbose=False)), ("modelo", registro()[nombre])]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = cross_val_predict(pipe, X_tr, y_tr, cv=cv5, method="predict_proba", n_jobs=-1)[:, 1]
        costos = [costo_normalizado(y_tr, (p >= u).astype(int)) for u in umbrales]
        ax.plot(umbrales, costos, label=nombre, color=col, lw=2)
        i = int(np.argmin(costos))
        ax.plot(umbrales[i], costos[i], "o", color=col, ms=8, zorder=5)

    ax.axvline(0.5, color=COLORES["gris"], ls="--", lw=1.2)
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    titulo(
        ax, "El umbral óptimo no es 0,5", "Costo esperado por hogar (FN×5 + FP×1) · CV out-of-fold"
    )
    ax.set_xlabel("Umbral de decisión")
    ax.set_ylabel("Costo por hogar")
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=9)
    fuente_inec(fig)
    guardar(fig, "03_umbral")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    print("Regenerando figuras del informe...")
    fig_distribucion()
    print("  ✓ 01_distribucion")
    fig_ranking_modelos()
    print("  ✓ 02_ranking_modelos")
    fig_umbral()
    print("  ✓ 03_umbral")
    print(f"\n✔ Figuras en {FIG.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
