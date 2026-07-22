"""Evalúa todos los modelos del registry con el mismo protocolo (CV 5×10).

Guarda un checkpoint por modelo: si el proceso se interrumpe, se retoma sin
repetir lo ya hecho. La tabla final ordena por PR-AUC.
"""

import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from sobreendeudamiento.config import RAIZ, ruta
from sobreendeudamiento.features.build_features import (
    cargar_datos,
    construir_preprocesador,
)
from sobreendeudamiento.models.evaluate import cv_repetida, particion_holdout
from sobreendeudamiento.models.registry import registro

SCORING = [
    "average_precision",
    "roc_auc",
    "recall",
    "precision",
    "f1",
    "balanced_accuracy",
]

CKPT_DIR = RAIZ / "models" / "checkpoints"


def evaluar_modelo(nombre, estimador, X_tr, y_tr, cv) -> dict:
    """CV de un modelo dentro del pipeline completo. Devuelve medias y desvíos."""
    pipe = Pipeline(
        [
            ("prep", construir_preprocesador(X_tr, verbose=False)),
            ("modelo", estimador),
        ]
    )

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
    segundos = time.time() - t0

    fila = {"modelo": nombre, "segundos": round(segundos, 1)}
    for s in SCORING:
        fila[f"{s}"] = res[f"test_{s}"].mean()
        fila[f"{s}_sd"] = res[f"test_{s}"].std()
    return fila


def main() -> None:
    print("=" * 70)
    print("EVALUACIÓN DE MODELOS  —  CV 5×10, PR-AUC como criterio")
    print("=" * 70)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    X, y, _ = cargar_datos()
    X_tr, X_te, y_tr, y_te = particion_holdout(X, y)
    cv = cv_repetida()

    print(f"\nEntrenamiento: {len(X_tr):,} hogares  ·  {y_tr.mean():.1%} positivos")
    print(f"Modelos      : {len(registro())}")
    print(f"Folds/modelo : 50  (5×10)\n")

    filas = []
    for nombre, estimador in registro().items():
        ckpt = CKPT_DIR / f"{nombre}.joblib"

        if ckpt.exists():  # ya evaluado: se reutiliza
            fila = joblib.load(ckpt)
            print(f"  ✓ {nombre:14s} (checkpoint)  PR-AUC {fila['average_precision']:.4f}")
        else:
            print(f"  … {nombre:14s} evaluando…", end="", flush=True)
            fila = evaluar_modelo(nombre, estimador, X_tr, y_tr, cv)
            joblib.dump(fila, ckpt)
            print(
                f"\r  ✓ {nombre:14s} {fila['segundos']:6.1f}s   "
                f"PR-AUC {fila['average_precision']:.4f}"
            )
        filas.append(fila)

    # ---- Tabla comparativa ----
    tabla = (
        pd.DataFrame(filas).sort_values("average_precision", ascending=False).reset_index(drop=True)
    )
    tabla.index += 1

    cols = [
        "modelo",
        "average_precision",
        "roc_auc",
        "recall",
        "precision",
        "balanced_accuracy",
        "segundos",
    ]
    print("\n" + "=" * 70)
    print("RANKING POR PR-AUC")
    print("=" * 70)
    print(tabla[cols].to_string(float_format=lambda x: f"{x:.4f}" if x < 100 else f"{x:.1f}"))

    # ---- Guardar resultado completo ----
    salida = ruta("modelos") / "comparacion_modelos.parquet"
    tabla.to_parquet(salida)
    print(f"\n✔ Guardado: {salida.relative_to(RAIZ)}")

    print(f"\n  Referencia (art. R, mejor modelo): recall 61,75%")
    mejor = tabla.iloc[0]
    print(
        f"  Mejor por PR-AUC ahora: {mejor['modelo']} "
        f"(recall {mejor['recall']:.1%}, PR-AUC {mejor['average_precision']:.4f})"
    )


if __name__ == "__main__":
    main()
