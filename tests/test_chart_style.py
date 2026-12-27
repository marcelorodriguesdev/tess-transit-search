"""Tests of the shared chart style."""

import plotly.graph_objects as go
from matplotlib.backends.backend_agg import FigureCanvasAgg

from src import chart_style


def test_static_legend_stays_outside_the_axes():
    figure, axes = chart_style.new_static_figure(6, 4)
    axes.scatter([1, 10], [300, 1000], label="known")
    chart_style.set_static_log_axis(axes, "x", (1, 10))
    chart_style.label_static(axes, "Title", "Period [days]", "Depth [ppm]")
    chart_style.add_static_legend(axes, "Status", 1)
    chart_style.add_static_source(figure, "Data: test")
    FigureCanvasAgg(figure).draw()
    legend = axes.get_legend().get_window_extent()
    title = figure._suptitle.get_window_extent()
    assert axes.get_window_extent().y1 <= legend.y0 < legend.y1 <= title.y0
    assert [tick.get_text() for tick in axes.get_xticklabels()] == ["1", "10"]
    assert all(spine.get_visible() for spine in axes.spines.values())


def test_plotly_style_uses_plain_numbers_and_outside_legend():
    figure = go.Figure(go.Scatter(x=[1, 10], y=[1, 2]))
    chart_style.set_plotly_log_axis(figure, "x", (1, 1000))
    chart_style.style_plotly(figure, 400, "Data: test")
    assert figure.layout.xaxis.ticktext == ("1", "1,000")
    assert figure.layout.legend.y > 1
    assert "Data: test" in figure.layout.annotations[0].text
