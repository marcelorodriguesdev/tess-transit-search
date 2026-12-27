"""Shared chart style, adapted from the plots of the NASA Exoplanet Archive.

Kept from the archive: closed frame, inward ticks on all sides, units in square
brackets, a source line with the date, one marker shape per class, and names on
the points that matter. Changed: the legend stays outside the data area.
Reference: https://exoplanetarchive.ipac.caltech.edu/exoplanetplots/
"""

from collections.abc import Sequence

import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

INK = "#191919"
GRID = "#e4e4e4"
FIGURE_DPI = 160
TITLE_SIZE = 14
LABEL_SIZE = 13
TICK_SIZE = 11
NOTE_SIZE = 8.5


def new_static_figure(width: float, height: float) -> tuple[Figure, Axes]:
    """Create a Matplotlib figure with a closed frame and inward ticks.

    Parameters
    ----------
    width, height : float
        Size in inches.

    Returns
    -------
    tuple
        Figure and axes.
    """
    figure = Figure(figsize=(width, height), dpi=FIGURE_DPI, layout="constrained")
    axes = figure.add_subplot()
    axes.spines[:].set(color=INK, linewidth=1.4)
    axes.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        colors=INK,
        labelsize=TICK_SIZE,
    )
    axes.tick_params(which="major", length=7, width=1.2)
    axes.tick_params(which="minor", length=3.5, width=0.8)
    axes.set_axisbelow(True)
    return figure, axes


def label_static(axes: Axes, title: str, x_label: str, y_label: str) -> None:
    """Write the title and the axis labels.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes to label.
    title : str
        Title of the figure.
    x_label, y_label : str
        Quantity with its unit in square brackets.
    """
    axes.figure.suptitle(title, fontsize=TITLE_SIZE, color=INK)
    axes.set_xlabel(x_label, fontsize=LABEL_SIZE, color=INK)
    axes.set_ylabel(y_label, fontsize=LABEL_SIZE, color=INK)


def add_static_source(figure: Figure, source: str) -> None:
    """Write the data source and the date below the plot.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to annotate.
    source : str
        Data source and date.
    """
    figure.supxlabel(
        source, x=0.99, ha="right", fontsize=NOTE_SIZE, style="italic", color=INK
    )


def add_static_legend(axes: Axes, title: str, columns: int) -> None:
    """Place the legend above the frame, outside the data area.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes with labelled marks.
    title : str
        Meaning of the classes.
    columns : int
        Number of columns.
    """
    axes.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncols=columns,
        title=title,
        title_fontsize=TICK_SIZE,
        fontsize=TICK_SIZE,
        frameon=False,
        labelcolor=INK,
    )


def set_static_log_axis(axes: Axes, name: str, ticks: Sequence[float]) -> None:
    """Use a logarithmic axis with plain numbers instead of powers of ten.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Axes to change.
    name : str
        ``x`` or ``y``.
    ticks : sequence of float
        Labelled values, in the unit of the axis.
    """
    getattr(axes, f"set_{name}scale")("log")
    axis = getattr(axes, f"{name}axis")
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    axis.set_minor_formatter(NullFormatter())


def style_plotly(figure: go.Figure, height: int, source: str) -> go.Figure:
    """Apply the shared interactive layout.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure to modify.
    height : int
        Height in pixels.
    source : str
        Data source and date, written below the plot.

    Returns
    -------
    plotly.graph_objects.Figure
        The same figure.
    """
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin={"l": 70, "r": 20, "t": 60, "b": 90},
        font={"color": INK, "size": 13},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
    )
    figure.add_annotation(
        text=f"<i>{source}</i>",
        xref="paper",
        yref="paper",
        x=1,
        y=0,
        yshift=-75,
        xanchor="right",
        showarrow=False,
        font={"size": 11},
    )
    axis = {
        "showline": True,
        "mirror": "ticks",
        "linecolor": INK,
        "linewidth": 1.4,
        "ticks": "inside",
        "tickcolor": INK,
        "gridcolor": GRID,
        "zeroline": False,
    }
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    return figure


def set_plotly_log_axis(figure: go.Figure, name: str, ticks: Sequence[float]) -> None:
    """Use a logarithmic axis with plain numbers.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        Figure to change.
    name : str
        ``x`` or ``y``.
    ticks : sequence of float
        Labelled values, in the unit of the axis.
    """
    update = getattr(figure, f"update_{name}axes")
    update(
        type="log",
        tickvals=list(ticks),
        ticktext=[f"{value:,g}" for value in ticks],
    )
