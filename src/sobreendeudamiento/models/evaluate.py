"""Protocolo de evaluación: métricas, validación cruzada y costo esperado.

Este módulo NO entrena modelos. Define CÓMO se los juzga, y esa decisión
se toma antes de ver un solo resultado (para no elegir la métrica que
favorece al modelo que ya nos gustó).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from sobreendeudamiento.config import CONFIG

SEMILLA = CONFIG["proyecto"]["semilla"]
COSTO_FN = CONFIG["evaluacion"]["costos"]["falso_negativo"]  # 5
COSTO_FP = CONFIG["evaluacion"]["costos"]["falso_positivo"]  # 1


def particion_holdout(X, y):
    """Separa el 20% de test retenido, estratificado.

    Este conjunto NO se toca hasta que el modelo final está elegido. Es la
    única estimación honesta del desempeño en datos nuevos.
    """
    return train_test_split(
        X,
        y,
        test_size=CONFIG["evaluacion"]["test_size"],
        stratify=y,
        random_state=SEMILLA,
    )


def cv_repetida() -> RepeatedStratifiedKFold:
    """5 repeticiones × 10 pliegues, estratificada. Idéntico al artículo en R.

    Estratificada = cada pliegue conserva la proporción 85/15. Sin esto, un
    pliegue podría quedar con muy pocos casos positivos y dar métricas erráticas.
    """
    cv = CONFIG["evaluacion"]["cv"]
    return RepeatedStratifiedKFold(
        n_splits=cv["n_splits"],
        n_repeats=cv["n_repeats"],
        random_state=SEMILLA,
    )


def costo_esperado(y_true, y_pred) -> float:
    """FN×5 + FP×1.  La métrica de POLÍTICA.

    Traduce los errores a consecuencias: no detectar un hogar vulnerable
    (falso negativo) cuesta 5× más que revisar de más uno sano (falso positivo).
    El 5:1 es un supuesto declarado en config.yaml.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COSTO_FN * fn + COSTO_FP * fp


def costo_normalizado(y_true, y_pred) -> float:
    """Costo por hogar: comparable entre muestras de distinto tamaño."""
    return costo_esperado(y_true, y_pred) / len(y_true)


# Métricas que solo necesitan la CLASE predicha (dependen del umbral)
def _metricas_umbral(y_true, y_pred) -> dict[str, float]:
    return {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "costo_norm": costo_normalizado(y_true, y_pred),
    }


# Métricas que usan la PROBABILIDAD (independientes del umbral)
def _metricas_prob(y_true, y_score) -> dict[str, float]:
    return {
        "pr_auc": average_precision_score(y_true, y_score),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def evaluar_predicciones(y_true, y_pred, y_score) -> dict[str, float]:
    """Todas las métricas de una tanda de predicciones."""
    return {**_metricas_prob(y_true, y_score), **_metricas_umbral(y_true, y_pred)}


def umbral_optimo_costo(y_true, y_score) -> tuple[float, float]:
    """Busca el umbral que MINIMIZA el costo esperado.

    Aquí está la corrección central al artículo: en vez de usar 0,5 por
    convención, se recorre todo el rango de umbrales y se elige el que menos
    cuesta según la matriz 5:1. Devuelve (umbral, costo_por_hogar).
    """
    umbrales = np.linspace(0.01, 0.99, 99)
    costos = [costo_normalizado(y_true, (y_score >= u).astype(int)) for u in umbrales]
    i = int(np.argmin(costos))
    return float(umbrales[i]), float(costos[i])


def tabla_metricas(resultados: dict[str, dict]) -> pd.DataFrame:
    """Ordena un diccionario {modelo: métricas} en tabla, por PR-AUC."""
    return pd.DataFrame(resultados).T.sort_values("pr_auc", ascending=False).round(4)
