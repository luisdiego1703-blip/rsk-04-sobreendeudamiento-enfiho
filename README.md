![Sobreendeudamiento de los hogares](docs/banner.svg)

![Python](https://img.shields.io/badge/Python-3.12-5A3E2B?style=flat-square&logo=python&logoColor=white)
![Técnica](https://img.shields.io/badge/técnica-clasificación_supervisada-80430C?style=flat-square)
![Técnica](https://img.shields.io/badge/técnica-DuckDB_%2F_SQL-80430C?style=flat-square)
![Estado](https://img.shields.io/badge/estado-terminado-0F663A?style=flat-square)
![Año](https://img.shields.io/badge/año-2026-24689B?style=flat-square)
![Datos](https://img.shields.io/badge/datos-ENFIHO_2022_·_INEC-6E625A?style=flat-square)

> **¿Qué características permiten identificar a los hogares costarricenses en situación de sobreendeudamiento, y qué modelo lo hace mejor cuando la clase de interés es minoritaria?**

---

## ☕ Descripción
Este proyecto migra a **Python** un análisis desarrollado originalmente en R sobre la **Encuesta Financiera a Hogares (ENFIHO) 2022** del INEC. La migración no fue una traducción literal: reveló y corrigió **tres problemas metodológicos** del trabajo original, lo que mejoró el desempeño predictivo y la validez de las conclusiones.

El sobreendeudamiento compromete el bienestar de los hogares y la estabilidad financiera del país. El análisis muestra que la vulnerabilidad no proviene de la exclusión del crédito, sino de la **sobreexposición** a él, formal e informal, y aporta evidencia para la focalización de políticas y la educación financiera.

## 🎯 Objetivo
Construir, comparar e interpretar modelos de clasificación supervisada que identifiquen hogares en situación de sobreendeudamiento a partir de variables sociodemográficas, económicas y financieras.

## 🗂️ Datos
| Aspecto | Detalle |
|---|---|
| Fuente | ENFIHO 2022, INEC |
| Muestra | 2 321 hogares (colapsados desde 6 928 registros de persona) |
| Población representada | ~1 741 894 hogares (factor de expansión) |
| Variables | 74 predictoras + 1 respuesta |
| Disponibilidad | **No se incluyen** por la licencia del INEC. Solicítelos en [inec.cr](https://www.inec.cr) y colóquelos en `data/raw/` |

| Respuesta | n | % | Definición |
|---|---:|---:|---|
| NoVulnerable | 1 984 | 85,5 % | Carga financiera < 30 % del ingreso |
| Sobreendeudamiento | 337 | 14,5 % | Carga financiera ≥ 30 % o incumplimiento |

El umbral del 30 % (estándar SUGEF/BCCR) coincide exactamente con los cortes empíricos del INEC.

## 🧪 Metodología
**Pipeline por capas**
1. **Ingesta:** `.sav` → Parquet → DuckDB, sin decisiones analíticas.
2. **Staging (SQL):** colapso persona → hogar, recodificación de 16 *skip patterns* y binarización de la respuesta.
3. **Diccionario:** veredicto auditable para cada una de las 603 variables.
4. **Mart:** base analítica final (2 321 × 74), con la fuga de información (*data leakage*) imposible por diseño.

**Modelado**
- Test retenido (20 %) y validación cruzada estratificada repetida 5 × 10.
- Selección por **PR-AUC** (*average precision*), robusta al desbalance; decisión por **recall** con umbral optimizado según una matriz de costos 5:1.
- **12 modelos:** logística, LDA, árbol, KNN, SVM, red neuronal, bagging, random forest, boosting, XGBoost, LightGBM y BalancedRF.
- **Interpretabilidad:** razones de odds y SHAP.

**Técnicas:** DuckDB/SQL, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP.

## 📈 Resultados principales
| Métrica | Artículo original (R) | Este proyecto (Python) |
|---|:---:|:---:|
| Hogares | 2 310 | 2 321 |
| Predictoras | 67 | 74 |
| Modelo ganador | SVM sigmoide | Regresión logística |
| Recall (test) | 61,75 % | **69,1 %** |

El modelo final generaliza sin sobreajuste: PR-AUC de 0,549 en test frente a 0,558 en validación cruzada.

**Hallazgos metodológicos**
- **Skip patterns:** excluir variables con más del 40 % de faltantes descartaba preguntas condicionales ("no aplica"), no datos perdidos. Se recuperaron 16 variables.
- **Umbral de decisión:** el "colapso" de los ensambles era un artefacto del umbral 0,5. Con el umbral optimizado por costo, el random forest pasa de **1,9 % a 78,4 %** de recall.
- **Perfil de riesgo:** el sobreendeudamiento está dominado por la exposición al crédito. Un préstamo personal multiplica por **14** los odds de sobreendeudamiento, y las casas de préstamo y los prestamistas muestran razones de odds de 9 a 11.

<p align="center"><img src="reports/figures/03_umbral.png" width="85%" alt="Costo esperado por hogar según el umbral de decisión para cada modelo"></p>

<details>
<summary><b>Más figuras</b></summary>

**Distribución de la variable respuesta:** el desbalance (85,5 % / 14,5 %) motiva usar PR-AUC en lugar de exactitud.

![Distribución](reports/figures/01_distribucion.png)

**Comparación de modelos por PR-AUC:** doce modelos con validación cruzada 5 × 10; la regresión logística domina.

![Ranking de modelos](reports/figures/02_ranking_modelos.png)
</details>

### Implicaciones
1. **Focalización:** priorizar los hogares con préstamos personales y crédito de fuentes informales.
2. **Educación financiera:** los hogares que declaran poder ahorrar pero no cubren una emergencia presentan un 18,2 % de sobreendeudamiento, una fragilidad enmascarada.
3. **Regulación del crédito informal:** casas de préstamo y prestamistas concentran riesgos elevados.

## ▶️ Cómo ejecutarlo
```bash
git clone https://github.com/luisdiego1703-blip/rsk-04-sobreendeudamiento-enfiho.git
cd rsk-04-sobreendeudamiento-enfiho
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```
Con `BASE_ENFIHO_2022.sav` en `data/raw/`, el proyecto completo se reconstruye con cinco comandos:
```bash
python -m sobreendeudamiento.data.ingest
python -m sobreendeudamiento.data.staging
python -m sobreendeudamiento.data.diccionario
python -m sobreendeudamiento.data.mart
python -m sobreendeudamiento.models.train
```
📄 **Bitácora técnica completa:** [`reports/bitacora.qmd`](reports/bitacora.qmd) · [`reports/bitacora.html`](reports/bitacora.html)

## 📁 Estructura
```
rsk-04-sobreendeudamiento-enfiho/
├── config/              # contrato del proyecto (config.yaml, dominios.yaml)
├── data/                # raw / interim / processed (no se versionan)
├── sql/                 # transformaciones por capas
├── src/sobreendeudamiento/
│   ├── data/            # ingesta, staging, diccionario, mart
│   ├── features/        # construcción de variables
│   ├── models/          # entrenamiento, evaluación, registro
│   └── viz/             # estilo y figuras
├── notebooks/           # exploración (EDA, protocolo, umbral)
├── reports/             # bitácora y figuras
├── docs/                # banner del repositorio
└── pyproject.toml · requirements*.txt
```

## 👥 Autor
**Luis Diego Chavarría Brenes** · Maestría en Estadística, Universidad de Costa Rica
📧 luisdiego.1703@gmail.com · 💼 [linkedin.com/in/ldcb](https://www.linkedin.com/in/ldcb)

## 📄 Licencia
Código y análisis bajo licencia MIT. Los datos de la ENFIHO 2022 están sujetos a la licencia del INEC.

---
<sub>☕ Parte del portafolio de <a href="https://github.com/luisdiego1703-blip">Luis Diego Chavarría Brenes</a> · Estadística, ciencia de datos y riesgo de crédito.</sub>
