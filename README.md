# 📊 Clasificación del Sobreendeudamiento de Hogares en Costa Rica: ENFIHO 2022

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL-FFF000?logo=duckdb&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2-150458?logo=pandas&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-006400)
![LightGBM](https://img.shields.io/badge/LightGBM-4.5-9ACD32)
![SHAP](https://img.shields.io/badge/SHAP-Interpretability-1E90FF)
![Matplotlib](https://img.shields.io/badge/Matplotlib-INEC_style-11557C?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)

## 🎯 Objetivo del Proyecto

Construir, comparar e interpretar modelos de clasificación supervisada que identifiquen hogares costarricenses en situación de sobreendeudamiento, a partir de variables sociodemográficas, económicas y financieras de la ENFIHO 2022 del INEC.

---

## 📖 Descripción

Este proyecto migra a Python un análisis originalmente desarrollado en R sobre la **Encuesta Financiera a Hogares (ENFIHO) 2022** del Instituto Nacional de Estadística y Censos (INEC). La migración no fue una traducción literal: reveló y corrigió **tres problemas metodológicos** del trabajo original, mejorando tanto el desempeño predictivo como la validez de las conclusiones.

### ¿Por qué es importante?

El sobreendeudamiento compromete el bienestar de los hogares y la estabilidad financiera del país. Este análisis identifica que la vulnerabilidad financiera no proviene de la exclusión del crédito, sino de la **sobre-exposición** a él —formal e informal—, ofreciendo evidencia para políticas de focalización y educación financiera.

---

## 📊 Dataset

- **Fuente**: ENFIHO 2022 — INEC
- **País**: Costa Rica
- **Tamaño de muestra**: 2 321 hogares (colapsados desde 6 928 registros de persona)
- **Variables analizadas**: 74 predictoras + 1 variable respuesta
- **Población representada**: ~1 741 894 hogares (factor de expansión)

### Variable Respuesta

| Categoría | n | % | Definición |
|:----------|:-:|:-:|:-----------|
| NoVulnerable | 1 984 | 85,5 % | Carga financiera < 30 % del ingreso |
| Sobreendeudamiento | 337 | 14,5 % | Carga financiera ≥ 30 % o incumplimiento |

El umbral del 30 % (estándar SUGEF/BCCR) coincide **exactamente** con los cortes empíricos del INEC.

---

## 🔬 Metodología

### Pipeline de Datos (arquitectura por capas)

1. **Ingesta**: `.sav` (SPSS) → Parquet → DuckDB, sin decisiones analíticas
2. **Staging (SQL)**: colapso persona→hogar, recodificación de 16 *skip patterns*, binarización de la respuesta
3. **Diccionario**: veredicto auditable para cada una de las 603 variables
4. **Mart**: base analítica final (2 321 × 74), con *data leakage* imposible por diseño

### Modelado

- **Protocolo**: test retenido (20 %) + validación cruzada repetida 5×10 estratificada
- **Métrica de selección**: PR-AUC (*average precision*), robusta al desbalance
- **Métrica de decisión**: recall, con umbral optimizado por costo esperado (matriz 5:1)
- **12 modelos comparados**: logística, LDA, árbol, KNN, SVM, red neuronal, bagging, random forest, boosting, XGBoost, LightGBM, BalancedRF
- **Interpretabilidad**: coeficientes (odds ratios) + SHAP

### Hallazgos Metodológicos

✅ **Skip patterns**: La regla de excluir variables con >40 % de faltantes descartaba variables cuyos NULL eran preguntas condicionales del cuestionario ("no aplica"), no datos perdidos → 16 variables recuperadas.

✅ **Umbral de decisión**: El "colapso" de los ensambles era un artefacto de evaluar al umbral 0,5. Optimizado por costo, el Random Forest pasa de **1,9 % a 78,4 %** de recall.

✅ **Perfil de riesgo**: El sobreendeudamiento está dominado por la exposición al crédito. Un préstamo personal multiplica por **14** los odds de sobreendeudamiento.

---

## 🛠️ Herramientas y Tecnologías

- **Lenguaje**: Python 3.12
- **Entorno**: VS Code, venv, Ruff, Black
- **Paquetes principales**:
  - `pandas`, `pyreadstat`, `pyarrow` — manipulación e ingesta
  - `duckdb` — motor SQL analítico embebido
  - `scikit-learn`, `imbalanced-learn`, `xgboost`, `lightgbm` — modelado
  - `shap` — interpretabilidad
  - `matplotlib`, `seaborn` — visualización (estilo INEC)

---

## 📊 Resultados

| Métrica | Artículo original (R) | Este proyecto (Python) |
|:--------|:---------------------:|:----------------------:|
| Hogares | 2 310 | 2 321 |
| Predictoras | 67 | 74 |
| Modelo ganador | SVM sigmoide | Regresión logística |
| Recall (test) | 61,75 % | **69,1 %** |

El modelo final generaliza sin sobreajuste: PR-AUC en test (0,549) consistente con validación cruzada (0,558).

---

## 📊 Visualizaciones

El proyecto genera figuras con estilo editorial basado en los estándares del INEC (paleta `#2A6F97` / `#C97D40`, títulos a la izquierda, grilla horizontal).

### Distribución de la variable respuesta

![Distribución](reports/figures/01_distribucion.png)

El desbalance de clases (85,5 % / 14,5 %) es la característica central del problema y motiva el uso de PR-AUC en lugar de *accuracy*.

### Comparación de modelos por PR-AUC

![Ranking de modelos](reports/figures/02_ranking_modelos.png)

Doce modelos evaluados con validación cruzada 5×10. La regresión logística (naranja) domina en la métrica robusta al desbalance.

### El umbral óptimo no es 0,5

![Curva costo-umbral](reports/figures/03_umbral.png)

Costo esperado por hogar según el umbral de decisión. Los puntos marcan el mínimo de cada modelo: casi todos caen lejos de 0,5, cerca de la prevalencia. Esta figura demuestra que el "colapso" de los ensambles reportado en la literatura previa es un artefacto del umbral por defecto.
## 💡 Implicaciones y Recomendaciones

### Para Política Pública

1. **Focalización**: Los hogares con préstamos personales y de fuentes informales son el objetivo prioritario de intervención.
2. **Educación financiera**: El módulo de ahorro revela hogares que declaran poder ahorrar pero no cubren una emergencia (18,2 % de sobreendeudamiento) — fragilidad enmascarada.
3. **Regulación del crédito informal**: Casas de préstamos y prestamistas muestran odds ratios elevados (9-11).

---

## 🔄 Reproducibilidad

El proyecto se reconstruye desde el `.sav` original con cinco comandos:

    python -m sobreendeudamiento.data.ingest
    python -m sobreendeudamiento.data.staging
    python -m sobreendeudamiento.data.diccionario
    python -m sobreendeudamiento.data.mart
    python -m sobreendeudamiento.models.train

> Los datos de la ENFIHO no se incluyen por licencia del INEC. Solicítelos en [inec.cr](https://www.inec.cr) y colóquelos en `data/raw/`.

📄 **Bitácora técnica completa**: [reports/bitacora.html](reports/bitacora.html)

---

## 👤 Autor

**Luis Diego Chavarría-Brenes**

- 📧 Email: luisdiego.1703@gmail.com
- 💼 LinkedIn: [www.linkedin.com/in/ldcb](https://www.linkedin.com/in/ldcb)
- 🎓 Estudiante de Maestría en Estadística, Universidad de Costa Rica

---

## 📄 Licencia

Este proyecto utiliza datos de la ENFIHO 2022 del INEC (sujetos a su licencia). El código y análisis están disponibles bajo licencia MIT.

---

## 📊 Estadísticas del Proyecto

- **Líneas de código**: ~1 200+
- **Variables procesadas**: 603
- **Skip patterns recuperados**: 16
- **Modelos evaluados**: 12
- **Métricas reportadas**: 8

---

**⭐ Si este proyecto te fue útil, considera darle una estrella en GitHub.**