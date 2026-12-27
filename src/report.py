"""Figures, tables and summaries for the site, README and notebook."""

import html
import json
import platform
from dataclasses import asdict
from datetime import date
from importlib import metadata
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.chart_style import (
    INK,
    add_static_legend,
    add_static_source,
    label_static,
    new_static_figure,
    set_plotly_log_axis,
    set_static_log_axis,
    style_plotly,
)
from src.config import Config
from src.crossmatch import KNOWN_TCE, KNOWN_TOI, NEW

CLASS_STYLES = {
    KNOWN_TOI: ("#257de0", "o", "circle"),
    KNOWN_TCE: ("#f47230", "s", "square"),
    NEW: ("#00b894", "D", "diamond"),
}
CLASS_LABELS = {
    KNOWN_TOI: "Known TOI",
    KNOWN_TCE: "Known TCE",
    NEW: "New, no catalog match",
}
SEQUENTIAL = ["#f3f7fd", "#a9cbf3", "#5b9fe8", "#257de0", "#134a8a"]
PERIOD_TICKS = (0.5, 1, 2, 5, 10)
DEPTH_TICKS = (300, 1000, 3000, 10000)
SOURCE = "Data: TESS SPOC, ExoFOP, MAST TCE"
PACKAGES = (
    "lightkurve",
    "astropy",
    "astroquery",
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "plotly",
)


def software_versions() -> dict[str, str]:
    """Collect the versions of Python and of the analysis packages.

    Returns
    -------
    dict of str to str
        Package name and version.
    """
    versions = {name: metadata.version(name) for name in PACKAGES}
    return {"python": platform.python_version(), **versions}


def build_summary(
    detections: pd.DataFrame,
    vetting: pd.DataFrame,
    n_targets: int,
    toi_date: str,
    config: Config,
    run_date: date,
) -> dict[str, object]:
    """Summarize a run for the site and the README.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detection table.
    vetting : pandas.DataFrame
        Vetting table of new detections.
    n_targets : int
        Number of stars searched.
    toi_date : str
        Latest modification date in the TOI table.
    config : Config
        Analysis configuration.
    run_date : date
        Date of the run.

    Returns
    -------
    dict
        JSON-serializable counts, seed, profile and versions.
    """
    classes = detections["classification"].value_counts()
    status = vetting.drop_duplicates("detection_id")["status"].value_counts()
    return {
        "run_date": run_date.isoformat(),
        "toi_table_date": toi_date,
        "n_targets": n_targets,
        "n_targets_with_detection": int(detections["tic_id"].nunique()),
        "n_detections": len(detections),
        "classification_counts": {k: int(classes.get(k, 0)) for k in CLASS_STYLES},
        "vetting_counts": {str(k): int(v) for k, v in status.items()},
        "random_seed": config.random_seed,
        "search_profile": config.profile,
        "software_versions": software_versions(),
    }


def write_json(path: Path, content: dict[str, object]) -> None:
    """Write a dictionary as indented JSON.

    Parameters
    ----------
    path : Path
        Output file.
    content : dict
        JSON-serializable content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def plot_detections(detections: pd.DataFrame, path: Path) -> None:
    """Save the depth-period diagram of all detections.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detection table (days, ppm).
    path : Path
        Output PNG.
    """
    figure, axes = new_static_figure(8, 5.6)
    for name, (color, marker, _) in CLASS_STYLES.items():
        rows = detections[detections["classification"] == name]
        axes.scatter(
            rows["period_days"],
            rows["depth_ppm"],
            s=60,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=1.2,
            label=f"{CLASS_LABELS[name]} ({len(rows)})",
            zorder=3,
        )
    for row in detections[detections["classification"] == NEW].itertuples():
        axes.annotate(
            f"TIC {row.tic_id}",
            (row.period_days, row.depth_ppm),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    set_static_log_axis(axes, "x", PERIOD_TICKS)
    set_static_log_axis(axes, "y", DEPTH_TICKS)
    label_static(
        axes,
        "Transit depth and orbital period of the detections",
        "Period [days]",
        "Transit depth [ppm]",
    )
    add_static_legend(axes, "Catalog status (candidates, not planets)", 3)
    add_static_source(figure, SOURCE)
    figure.savefig(path)


def completeness_matrix(
    completeness: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Arrange completeness by depth (rows) and period (columns).

    Parameters
    ----------
    completeness : pandas.DataFrame
        Output of ``summarize_completeness`` (days, ppm).

    Returns
    -------
    tuple
        Matrix, period labels in days and depth labels in ppm.
    """
    matrix = completeness.pivot(
        index="depth_min_ppm", columns="period_min_days", values="completeness"
    )
    periods = completeness.drop_duplicates("period_min_days").sort_values(
        "period_min_days"
    )
    depths = completeness.drop_duplicates("depth_min_ppm").sort_values("depth_min_ppm")
    return (
        matrix,
        [f"{r.period_min_days:g}–{r.period_max_days:g}" for r in periods.itertuples()],
        [f"{r.depth_min_ppm:g}–{r.depth_max_ppm:g}" for r in depths.itertuples()],
    )


def plot_completeness(completeness: pd.DataFrame, path: Path) -> None:
    """Save the completeness heat map with counts in each cell.

    Parameters
    ----------
    completeness : pandas.DataFrame
        Output of ``summarize_completeness`` (days, ppm).
    path : Path
        Output PNG.
    """
    matrix, periods, depths = completeness_matrix(completeness)
    counts = completeness.pivot(
        index="depth_min_ppm", columns="period_min_days", values="n_injected"
    )
    figure, axes = new_static_figure(7.5, 5.4)
    colors = mpl.colors.LinearSegmentedColormap.from_list("blues", SEQUENTIAL)
    image = axes.pcolormesh(
        matrix.to_numpy(), cmap=colors, vmin=0, vmax=1, edgecolor="white", linewidth=2
    )
    for (row, column), value in np.ndenumerate(matrix.to_numpy()):
        axes.text(
            column + 0.5,
            row + 0.5,
            f"{value:.0%}\n(n={counts.iloc[row, column]})",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if value > 0.6 else INK,
        )
    axes.set_xticks(np.arange(len(periods)) + 0.5, periods)
    axes.set_yticks(np.arange(len(depths)) + 0.5, depths)
    axes.tick_params(length=0)
    label_static(
        axes,
        "Fraction of injected transits recovered by the search",
        "Injected period [days]",
        "Injected depth [ppm]",
    )
    bar = figure.colorbar(image, ax=axes, label="Recovered fraction [%]")
    bar.ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, symbol=""))
    add_static_source(figure, "Data: TESS SPOC (MAST). n: injected transits per cell")
    figure.savefig(path)


def interactive_detections(detections: pd.DataFrame) -> go.Figure:
    """Build the interactive depth-period diagram.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detection table (days, ppm).

    Returns
    -------
    plotly.graph_objects.Figure
        Scatter plot with hover details.
    """
    figure = go.Figure()
    for name, (color, _, symbol) in CLASS_STYLES.items():
        rows = detections[detections["classification"] == name]
        figure.add_scatter(
            x=rows["period_days"],
            y=rows["depth_ppm"],
            mode="markers",
            name=f"{CLASS_LABELS[name]} ({len(rows)})",
            marker={
                "color": color,
                "symbol": symbol,
                "size": 11,
                "line": {"color": "white", "width": 1.5},
            },
            customdata=rows[["tic_id", "snr", "sde"]],
            hovertemplate=(
                "TIC %{customdata[0]}<br>Period %{x:.5f} d<br>Depth %{y:.0f} ppm"
                "<br>SNR %{customdata[1]:.1f}<br>SDE %{customdata[2]:.1f}"
            ),
        )
    new = detections[detections["classification"] == NEW]
    figure.add_scatter(
        x=new["period_days"],
        y=new["depth_ppm"],
        mode="text",
        text=[f"  TIC {tic_id}" for tic_id in new["tic_id"]],
        textposition="middle right",
        hoverinfo="skip",
        showlegend=False,
    )
    set_plotly_log_axis(figure, "x", PERIOD_TICKS)
    set_plotly_log_axis(figure, "y", DEPTH_TICKS)
    figure.update_xaxes(title="Period [days]")
    figure.update_yaxes(title="Transit depth [ppm]")
    style_plotly(figure, 540, SOURCE)
    # Room for a three-line legend below the Plotly toolbar on narrow screens.
    figure.update_layout(margin_t=105)
    return figure


def interactive_completeness(completeness: pd.DataFrame) -> go.Figure:
    """Build the interactive completeness heat map.

    Parameters
    ----------
    completeness : pandas.DataFrame
        Output of ``summarize_completeness`` (days, ppm).

    Returns
    -------
    plotly.graph_objects.Figure
        Heat map with confidence limits on hover.
    """
    matrix, periods, depths = completeness_matrix(completeness)
    details = np.dstack(
        [
            completeness.pivot(
                index="depth_min_ppm", columns="period_min_days", values=name
            )
            for name in ("n_injected", "completeness_low", "completeness_high")
        ]
    )
    values = matrix.to_numpy()
    positions = np.linspace(0, 1, len(SEQUENTIAL))
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=periods,
            y=depths,
            zmin=0,
            zmax=1,
            xgap=2,
            ygap=2,
            colorscale=[[p, c] for p, c in zip(positions, SEQUENTIAL, strict=True)],
            colorbar={"title": "Recovered", "tickformat": ".0%"},
            texttemplate="%{z:.0%}",
            customdata=details,
            hovertemplate=(
                "Period %{x} d<br>Depth %{y} ppm<br>Recovered %{z:.0%} of "
                "%{customdata[0]}<br>95% interval %{customdata[1]:.0%}–"
                "%{customdata[2]:.0%}<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title="Injected period [days]", type="category")
    figure.update_yaxes(title="Injected depth [ppm]", type="category")
    style_plotly(figure, 500, "Data: TESS SPOC (MAST)")
    figure.update_xaxes(ticks="")
    figure.update_yaxes(ticks="")
    return figure


def interactive_fold(folded: pd.DataFrame, period_days: float) -> go.Figure:
    """Build the interactive phase-folded light curve.

    Parameters
    ----------
    folded : pandas.DataFrame
        Columns ``phase`` and ``flux_ppm``.
    period_days : float
        Folding period in days.

    Returns
    -------
    plotly.graph_objects.Figure
        Phase in hours from mid-transit against relative flux in ppm.
    """
    figure = go.Figure(
        go.Scatter(
            x=folded["phase"] * period_days * 24.0,
            y=folded["flux_ppm"],
            mode="markers",
            marker={"color": CLASS_STYLES[KNOWN_TOI][0], "size": 6},
            hovertemplate="%{x:.2f} h<br>%{y:.0f} ppm<extra></extra>",
        )
    )
    figure.update_xaxes(title="Time from mid-transit [hours]")
    figure.update_yaxes(title="Relative flux [ppm]")
    return style_plotly(figure, 380, "Data: TESS SPOC (MAST), binned in phase")


def detection_limits(completeness: pd.DataFrame, target: float) -> pd.DataFrame:
    """Find the shallowest depth bin that reaches a completeness target.

    Every deeper bin in the same period range must also reach the target.

    Parameters
    ----------
    completeness : pandas.DataFrame
        Output of ``summarize_completeness`` (days, ppm).
    target : float
        Required recovered fraction.

    Returns
    -------
    pandas.DataFrame
        Period range in days and depth limit in ppm (NaN if never reached).
    """
    rows = []
    for (low, high), group in completeness.groupby(
        ["period_min_days", "period_max_days"]
    ):
        limit = float("nan")
        for cell in group.sort_values("depth_min_ppm", ascending=False).itertuples():
            if cell.completeness < target:
                break
            limit = cell.depth_min_ppm
        rows.append(
            {
                "period_min_days": low,
                "period_max_days": high,
                "depth_limit_ppm": limit,
            }
        )
    return pd.DataFrame(rows)


def sortable_table(table: pd.DataFrame, caption: str) -> str:
    """Render an HTML table that ``site/sortable.js`` makes sortable.

    Parameters
    ----------
    table : pandas.DataFrame
        Data to show.
    caption : str
        Accessible caption.

    Returns
    -------
    str
        HTML markup with escaped content.
    """
    heads = "".join(
        f'<th scope="col"><button type="button">{html.escape(str(name))}</button></th>'
        for name in table.columns
    )
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
        for row in table.itertuples(index=False)
    )
    return (
        f'<div class="table-responsive"><table class="table sortable">'
        f"<caption>{html.escape(caption)}</caption>"
        f"<thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def format_detections(detections: pd.DataFrame) -> pd.DataFrame:
    """Select and round the columns shown on the site.

    Parameters
    ----------
    detections : pandas.DataFrame
        Detection table.

    Returns
    -------
    pandas.DataFrame
        Display table with units in the headings.
    """
    return pd.DataFrame(
        {
            "TIC": detections["tic_id"],
            "Period (d)": detections["period_days"].map("{:.5f}".format),
            "T0 (BJD_TDB)": detections["t0_bjd_tdb"].map("{:.4f}".format),
            "Duration (h)": detections["duration_hours"].map("{:.2f}".format),
            "Depth (ppm)": detections["depth_ppm"].map("{:.0f}".format),
            "SNR": detections["snr"].map("{:.1f}".format),
            "SDE": detections["sde"].map("{:.1f}".format),
            "Transits": detections["n_transits"],
            "Sectors": detections["sectors"],
            "Status": detections["classification"],
            "Match": detections["match_name"].fillna(""),
        }
    )


def display_text(value: float, digits: int) -> str:
    """Format a number, or state that it is not available.

    Parameters
    ----------
    value : float
        Number in any unit.
    digits : int
        Decimal places.

    Returns
    -------
    str
        Rounded number, or ``not available`` for NaN.
    """
    return "not available" if pd.isna(value) else f"{value:.{digits}f}"


def candidate_checklist(vetting: pd.DataFrame, detection_id: str) -> pd.DataFrame:
    """Build the checklist shown on one candidate card.

    Parameters
    ----------
    vetting : pandas.DataFrame
        Vetting table.
    detection_id : str
        Detection identifier.

    Returns
    -------
    pandas.DataFrame
        Check, result, value and meaning.
    """
    rows = vetting[vetting["detection_id"] == detection_id]
    return pd.DataFrame(
        {
            "Check": rows["check"].str.replace("_", " "),
            "Result": rows["result"],
            "Value": rows["value"].map(lambda value: display_text(value, 2)),
            "Meaning": rows["detail"],
        }
    )


def settings_table(settings: object) -> pd.DataFrame:
    """List the parameters of one configuration section.

    Parameters
    ----------
    settings : object
        Dataclass instance from :mod:`src.config`; units are in the names.

    Returns
    -------
    pandas.DataFrame
        Parameter names and values as text.
    """
    values = asdict(settings)
    return pd.DataFrame(
        {"Parameter": list(values), "Value": [str(v) for v in values.values()]}
    )


def reference_page(markdown: str) -> str:
    """Remove the top heading of ``references.md`` for the site page.

    Parameters
    ----------
    markdown : str
        Content of ``references/references.md``.

    Returns
    -------
    str
        Markdown without the first level-one heading.
    """
    lines = markdown.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    return "\n".join(lines).strip()


def variability_note(
    period_days: float, duration_hours: float, secondary_sigma: float, limit: float
) -> str:
    """Warn that a long dip looks like stellar variability.

    The note informs the reader. It does not change the vetting status.

    Parameters
    ----------
    period_days : float
        Period in days.
    duration_hours : float
        Dip duration in hours.
    secondary_sigma : float
        Depth at the secondary phase in sigma; negative means brighter.
    limit : float
        Fraction of the period above which the note appears.

    Returns
    -------
    str
        Note, or an empty string for a short dip.
    """
    duty_cycle = duration_hours / (24.0 * period_days)
    if duty_cycle <= limit:
        return ""
    note = (
        f"The dip lasts {duty_cycle:.0%} of the period, which suggests stellar "
        "variability instead of a transit."
    )
    if secondary_sigma < 0:
        note += (
            f" The star is also brighter at the opposite phase "
            f"({abs(secondary_sigma):.1f} sigma)."
        )
    return note


def recovery_by_star(recoveries: pd.DataFrame) -> pd.DataFrame:
    """Count recovered injections for each star.

    Parameters
    ----------
    recoveries : pandas.DataFrame
        Injection table with ``tic_id`` and ``recovered``.

    Returns
    -------
    pandas.DataFrame
        Star, injections, recoveries and recovered percentage.
    """
    groups = recoveries.groupby("tic_id")["recovered"]
    table = groups.agg(["size", "sum"]).reset_index()
    return pd.DataFrame(
        {
            "TIC": table["tic_id"],
            "Injected": table["size"],
            "Recovered": table["sum"].astype(int),
            "Recovered (%)": (100 * table["sum"] / table["size"]).map("{:.0f}".format),
        }
    )
