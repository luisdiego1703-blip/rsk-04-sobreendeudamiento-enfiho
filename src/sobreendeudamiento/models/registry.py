"""Registro de modelos: los 10 del artículo en R + 3 modernos.

Cada modelo es un (nombre -> estimador) que se inserta en el MISMO pipeline
de preprocesamiento y se evalúa con el MISMO protocolo (CV 5×10, PR-AUC).
Comparar diez modelos deja de ser diez scripts y pasa a ser un bucle.
"""

from imblearn.ensemble import BalancedRandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from sobreendeudamiento.config import CONFIG

SEMILLA = CONFIG["proyecto"]["semilla"]

# Ratio para el balanceo de XGBoost/LightGBM: nº negativos / nº positivos ≈ 5.9
RATIO = (1 - 0.145) / 0.145


def registro() -> dict[str, object]:
    """Devuelve {nombre: estimador}. class_weight='balanced' = pesos de R."""
    return {
        # ---- Los 6 individuales del artículo ----
        "Logistica": LogisticRegression(
            solver="liblinear", class_weight="balanced", max_iter=2000, random_state=SEMILLA
        ),
        "LDA": LinearDiscriminantAnalysis(),  # no admite class_weight
        "Arbol": DecisionTreeClassifier(class_weight="balanced", random_state=SEMILLA),
        "KNN": KNeighborsClassifier(n_neighbors=15),  # no admite class_weight
        "SVM": SVC(class_weight="balanced", probability=True, random_state=SEMILLA),
        "RedNeuronal": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=500, early_stopping=True, random_state=SEMILLA
        ),
        # ---- Los 4 ensambles del artículo ----
        "Bagging": BaggingClassifier(n_estimators=100, random_state=SEMILLA, n_jobs=-1),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=SEMILLA, n_jobs=-1
        ),
        "BoostingGBM": GradientBoostingClassifier(random_state=SEMILLA),
        # (el Stacking lo añadimos aparte por ser más lento)
        # ---- 3 modernos: la propuesta de mejora ----
        "XGBoost": XGBClassifier(
            scale_pos_weight=RATIO, eval_metric="aucpr", random_state=SEMILLA, n_jobs=-1
        ),
        "LightGBM": LGBMClassifier(
            scale_pos_weight=RATIO, verbose=-1, random_state=SEMILLA, n_jobs=-1
        ),
        "BalancedRF": BalancedRandomForestClassifier(
            n_estimators=300,
            sampling_strategy="all",
            replacement=True,
            bootstrap=True,
            random_state=SEMILLA,
            n_jobs=-1,
        ),
    }
