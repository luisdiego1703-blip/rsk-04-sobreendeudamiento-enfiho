"""Carga de la configuración del proyecto.

Punto único de acceso a los parámetros. Ningún otro módulo lee YAML
ni define constantes: todos importan de aquí.
"""

from pathlib import Path
from typing import Any

import yaml

# Raíz del proyecto: este archivo está en src/sobreendeudamiento/config.py,
# así que subimos tres niveles.  parents[0]=sobreendeudamiento, [1]=src, [2]=raíz
RAIZ = Path(__file__).resolve().parents[2]

CONFIG_DIR = RAIZ / "config"


def cargar_config(nombre: str = "config.yaml") -> dict[str, Any]:
    """Lee un archivo YAML de config/ y lo devuelve como diccionario."""
    ruta = CONFIG_DIR / nombre
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró la configuración: {ruta}")
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta(clave: str, config: dict[str, Any] | None = None) -> Path:
    """Devuelve una ruta del config como Path ABSOLUTO.

    Evita el bug clásico de rutas relativas que se rompen según desde dónde
    se ejecute el script.
    """
    config = config or cargar_config()
    return RAIZ / config["rutas"][clave]


# Configuración cargada al importar: `from sobreendeudamiento.config import CONFIG`
CONFIG = cargar_config()
DOMINIOS = cargar_config("dominios.yaml")
