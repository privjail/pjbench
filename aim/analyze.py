import os
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from scripts.analysis_util import txt2df, Colors, show_figures

outdir = os.path.join(os.path.dirname(__file__), "..", "results", "aim")

pio.templates.default = "plotly_white"
linewidth = 2
itemwidth = 50
markersize = 8
log_axis = dict(type="log", dtick=1, minor=dict(ticks="inside", ticklen=5, showgrid=True))

trace_looks = {
    "privjail_local-isolation": dict(
        rank        = 1,
        color       = Colors.blue,
        dash        = "solid",
        marker      = "diamond",
        title       = "PrivJail (isolation)",
    ),
    "privjail_normal": dict(
        rank        = 2,
        color       = Colors.green,
        dash        = "dashdot",
        marker      = "square",
        title       = "PrivJail (normal)",
    ),
    "original": dict(
        rank        = 10,
        color       = Colors.red,
        dash        = "dot",
        marker      = "circle",
        title       = "Original",
    ),
}

def scatter_conf(key):
    tl = trace_looks[key]
    return dict(
        line_width        = linewidth,
        line_dash         = tl["dash"],
        marker_line_width = linewidth,
        marker_color      = tl["color"],
        marker_line_color = tl["color"],
        marker_symbol     = tl["marker"],
        marker_size       = markersize,
        name              = tl["title"],
        legendrank        = tl["rank"],
    )

def line_conf(key):
    tl = trace_looks[key]
    return dict(
        line_width = linewidth,
        line_color = tl["color"],
        line_dash  = tl["dash"],
        name       = tl["title"],
        legendrank = tl["rank"],
        showlegend = True,
    )

def base_fig():
    fig = go.Figure()
    fig.update_xaxes(
        showline       = True,
        linecolor      = "black",
        ticks          = "outside",
        title_standoff = 3,
    )
    fig.update_yaxes(
        showline       = True,
        linecolor      = "black",
        ticks          = "outside",
        title_standoff = 15,
    )
    fig.update_layout(
        width            = 350,
        height           = 270,
        margin           = dict(l=0, r=0, b=0, t=0),
        legend_itemwidth = itemwidth,
        legend_font_size = 14,
        font_family      = "Libertinus Sans, sans-serif",
        font_size        = 18,
    )
    return fig

def load_result(exec_type):
    file = os.path.join(outdir, f"{exec_type}.txt")

    df = txt2df([file], [
            r'epsilon *: *(?P<eps>\d+\.?\d*)',
            r'Data synthesis done *\((?P<time>\d+\.?\d*) *s\)',
        ], [
            r'Average Error: *(?P<error>\d+\.?\d*)',
        ])

    return df

def add_trace_dp_error(fig, exec_type):
    df = load_result(exec_type)

    xs = df.groupby("eps").mean().index
    ys = df.groupby("eps").mean()["error"]

    fig.add_trace(go.Scatter(
        x = xs,
        y = ys,
        **scatter_conf(exec_type),
    ))

def plot_error():
    fig = base_fig()

    add_trace_dp_error(fig, "original")
    add_trace_dp_error(fig, "privjail_normal")
    add_trace_dp_error(fig, "privjail_local-isolation")

    fig.update_xaxes(
        title_text = "ε",
        **log_axis,
    )
    fig.update_yaxes(
        title_text = "Average Error",
        rangemode  = "tozero",
    )
    fig.update_layout(
        legend            = dict(xanchor="right", x=0.99, yanchor="top", y=0.99),
        legend_traceorder = "reversed",
    )
    return fig

def add_trace_dp_time(fig, exec_type):
    df = load_result(exec_type)

    xs = df.groupby("eps").mean().index
    ys = df.groupby("eps").mean()["time"]
    print(ys)

    fig.add_trace(go.Scatter(
        x = xs,
        y = ys,
        **scatter_conf(exec_type),
    ))

def plot_time():
    fig = base_fig()

    add_trace_dp_time(fig, "original")
    add_trace_dp_time(fig, "privjail_normal")
    add_trace_dp_time(fig, "privjail_local-isolation")

    fig.update_xaxes(
        title_text = "ε",
        **log_axis,
    )
    fig.update_yaxes(
        title_text = "Execution Time (s)",
        rangemode  = "tozero",
    )
    fig.update_layout(
        legend = dict(xanchor="left", x=0.03, yanchor="top", y=0.99),
    )
    return fig

show_figures([
    ("Average Error", plot_error()),
    ("Execution Time", plot_time()),
])
