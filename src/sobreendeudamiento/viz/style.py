"""Estilo visual del proyecto: paleta INEC y utilidades de gráfico.

Uso típico en un notebook o script:

    from sobreendeudamiento.viz.style import aplicar_estilo, COLORES, fuente_inec
    aplicar_estilo()

Todo gráfico posterior hereda tipografía, paleta, grilla y márgenes.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

RUTA_ESTILO = Path(__file__).parent / "enfiho.mplstyle"

# ---------------------------------------------------------------------------
# PALETA
#
# Azul/naranja no es una elección estética arbitraria: sobrevive a la impresión
# en blanco y negro (los grises difieren) y a la deuteranopía/protanopía
# (~8% de los hombres). Rojo/verde falla en ambos casos.
#
# Asignación SUSTANTIVA: el naranja va a la clase minoritaria, que es la que
# importa. La estética sirve al argumento.
# ---------------------------------------------------------------------------
COLORES: dict[str, str] = {
    "azul": "#2A6F97",  # INEC primario
    "naranja": "#C97D40",  # INEC secundario
    "azul_claro": "#6B9AB8",
    "naranja_claro": "#D9A574",
    "azul_oscuro": "#1B4F63",
    "rojo": "#9E3B2F",
    "verde": "#3F6B4A",
    "gris": "#8C8C8C",
    "gris_claro": "#DDE3E8",
    "texto": "#3A3A3A",
    "texto_suave": "#6A6A6A",
}

# Colores por CLASE de la variable respuesta. Se usan en todo el proyecto
# para que el lector aprenda la asociación color -> clase una sola vez.
COLOR_CLASE: dict[str, str] = {
    "NoVulnerable": COLORES["azul"],
    "Sobreendeudamiento": COLORES["naranja"],
}

FUENTE_ENFIHO = "Fuente: elaboración propia con datos de la ENFIHO 2022 del INEC."


def aplicar_estilo() -> None:
    """Carga la hoja de estilo del proyecto.

    El eje de la grilla se fija por rcParams: matplotlib no admite `grid.axis`
    como clave del archivo .mplstyle (solo acepta on/off global).
    """
    plt.style.use(str(RUTA_ESTILO))
    plt.rcParams["axes.grid.axis"] = "y"


def titulo(ax: Axes, titulo: str, subtitulo: str | None = None) -> None:
    """Título en negrita + subtítulo opcional en gris, ambos a la izquierda.

    La jerarquía tipográfica (negrita/regular, oscuro/gris) hace el trabajo
    que en otros estilos hacen los recuadros y las líneas divisorias.
    """
    if subtitulo:
        ax.set_title(titulo, pad=26)
        ax.text(
            0.0,
            1.045,
            subtitulo,
            transform=ax.transAxes,
            fontsize=10,
            color=COLORES["texto_suave"],
            va="bottom",
        )
    else:
        ax.set_title(titulo)


def fuente_inec(fig: Figure, texto: str = FUENTE_ENFIHO) -> None:
    """Nota de fuente al pie. Requisito INEC: sin fuente no es publicable.

    Se reserva espacio real abajo (subplots_adjust) para que la nota sea
    visible tanto en pantalla como al guardar.
    """
    fig.subplots_adjust(bottom=0.16)
    fig.text(
        0.005,
        0.015,
        texto,
        fontsize=8.5,
        color=COLORES["texto_suave"],
        style="italic",
        ha="left",
        va="bottom",
    )


def formato_porcentaje(ax: Axes, eje: str = "y", decimales: int = 0) -> None:
    """Formatea un eje como porcentaje: 14.5 -> '14,5 %' (coma decimal, CR)."""

    def fmt(v, _):
        s = f"{v:.{decimales}f}".replace(".", ",")
        return f"{s} %"

    getattr(ax, f"{eje}axis").set_major_formatter(FuncFormatter(fmt))


def formato_miles(ax: Axes, eje: str = "y") -> None:
    """Separador de miles con espacio fino: 1984 -> '1 984' (norma ISO/INEC)."""

    def fmt(v, _):
        return f"{int(v):,}".replace(",", "\u2009")

    getattr(ax, f"{eje}axis").set_major_formatter(FuncFormatter(fmt))


def etiquetar_barras(
    ax: Axes,
    formato: str = "{:,.0f}",
    desplazamiento: float = 3.0,
    color: str | None = None,
) -> None:
    """Escribe el valor encima de cada barra.

    `formato` es una CADENA de formato (no un método), p. ej. "{:,.0f}".
    El separador de miles se convierte a espacio fino (norma ISO/INEC).

    Con la etiqueta junto al dato, el eje Y se vuelve casi redundante:
    menos tinta, más información. Recomendación de Tufte y de la guía INEC.
    """
    for barra in ax.patches:
        alto = barra.get_height()
        if alto == 0:
            continue
        etiqueta = formato.format(alto).replace(",", "\u2009")
        ax.annotate(
            etiqueta,
            xy=(barra.get_x() + barra.get_width() / 2, alto),
            xytext=(0, desplazamiento),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            color=color or COLORES["texto"],
            fontweight="bold",
        )


def guardar(fig: Figure, nombre: str, carpeta: Path | None = None) -> Path:
    """Guarda en reports/figures/ a 300 dpi (calidad de publicación)."""
    from sobreendeudamiento.config import ruta

    destino = carpeta or ruta("figuras")
    destino.mkdir(parents=True, exist_ok=True)
    p = destino / f"{nombre}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    return p
