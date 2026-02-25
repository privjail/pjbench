import os
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from scripts.analysis_util import txt2df, Colors, show_figures

outdir = os.path.join(os.path.dirname(__file__), "..", "results", "decision_tree")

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
    "manual_dp": dict(
        rank        = 10,
        color       = Colors.red,
        dash        = "dot",
        marker      = "circle",
        title       = "Manual DP",
    ),
    "sklearn": dict(
        rank        = 100,
        color       = Colors.grey,
        dash        = "dash",
        marker      = None,
        title       = "scikit-learn",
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
            r'eps *: *(?P<eps>\d+\.?\d*)',
            r'Decision tree constructed *\((?P<time>\d+\.?\d*) *s\)',
        ], [
            r'Accuracy: *(?P<accuracy>\d+\.?\d*)',
        ])

    return df

def add_trace_dp_accuracy(fig, exec_type):
    df = load_result(exec_type)

    xs = df.groupby("eps").mean().index
    ys = df.groupby("eps").mean()["accuracy"] * 100

    fig.add_trace(go.Scatter(
        x = xs,
        y = ys,
        **scatter_conf(exec_type),
    ))

def add_trace_sklearn_accuracy(fig):
    df = load_result("sklearn")

    accuracy = df["accuracy"].mean()

    fig.add_hline(
        y = accuracy * 100,
        **line_conf("sklearn"),
    )

def plot_accuracy():
    fig = base_fig()

    add_trace_dp_accuracy(fig, "manual_dp")
    add_trace_dp_accuracy(fig, "privjail_normal")
    add_trace_dp_accuracy(fig, "privjail_local-isolation")
    add_trace_sklearn_accuracy(fig)

    fig.update_xaxes(
        title_text = "ε",
        **log_axis,
    )
    fig.update_yaxes(
        title_text = "Accuracy (%)",
    )
    fig.update_layout(
        legend            = dict(xanchor="right", x=0.99, yanchor="bottom", y=0.03),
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

    add_trace_dp_time(fig, "manual_dp")
    add_trace_dp_time(fig, "privjail_normal")
    add_trace_dp_time(fig, "privjail_local-isolation")

    fig.update_xaxes(
        title_text = "ε",
        **log_axis,
    )
    fig.update_yaxes(
        title_text = "Execution Time (s)",
        **log_axis,
    )
    fig.update_layout(
        legend = dict(xanchor="right", x=0.99, yanchor="bottom", y=0.03),
    )
    return fig

def show_time_ratio():
    df_manual_dp = load_result("manual_dp")
    df_privjail_normal = load_result("privjail_normal")
    df_privjail_local_isolation = load_result("privjail_local-isolation")

    times_manual_dp = df_manual_dp.groupby("eps").mean()["time"]
    times_privjail_normal = df_privjail_normal.groupby("eps").mean()["time"]
    times_privjail_local_isolation = df_privjail_local_isolation.groupby("eps").mean()["time"]

    ratios = pd.DataFrame({
        "PrivJail (normal) / Manual DP": times_privjail_normal / times_manual_dp,
        "PrivJail (local isolation) / Manual DP": times_privjail_local_isolation / times_manual_dp,
        "PrivJail (local isolation) / PrivJail (normal)": times_privjail_local_isolation / times_privjail_normal,
    })
    print(ratios)
    print(ratios.describe())

show_time_ratio()
show_figures([
    ("Accuracy", plot_accuracy()),
    ("Execution Time", plot_time()),
])
