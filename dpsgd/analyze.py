import os
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
from scripts.analysis_util import txt2df, Colors, show_figures

outdir = os.path.join(os.path.dirname(__file__), "..", "results", "dpsgd")

pio.templates.default = "plotly_white"
linewidth = 2
markersize = 8

trace_looks = {
    "privjail_local-isolation": dict(
        rank        = 1,
        color       = Colors.blue,
        dash        = "solid",
        marker      = "diamond",
        pattern     = "/",
        title       = "PrivJail (isolation)",
    ),
    "privjail_normal": dict(
        rank        = 2,
        color       = Colors.green,
        dash        = "dashdot",
        marker      = "square",
        pattern     = "\\",
        title       = "PrivJail (normal)",
    ),
    "manual_dp": dict(
        rank        = 10,
        color       = Colors.red,
        dash        = "dot",
        marker      = "circle",
        pattern     = "",
        title       = "Manual DP",
    ),
}

def line_conf(key):
    tl = trace_looks[key]
    return dict(
        line_width = linewidth,
        line_dash  = tl["dash"],
        line_color = tl["color"],
        name       = tl["title"],
        legendrank = tl["rank"],
    )

def base_fig():
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.update_xaxes(
        showline       = True,
        linecolor      = "black",
        ticks          = "outside",
        title_standoff = 3,
        mirror         = True,
    )
    fig.update_yaxes(
        showline       = True,
        linecolor      = "black",
        ticks          = "outside",
        title_standoff = 15,
    )
    fig.update_layout(
        width              = 500,
        height             = 300,
        margin             = dict(l=0, r=0, b=0, t=30),
        legend_itemwidth   = 30,
        legend_orientation = "h",
        legend_yanchor     = "bottom",
        legend_y           = 1.02,
        legend_xanchor     = "left",
        legend_x           = 0,
        legend_font_size   = 14,
        font_family        = "Libertinus Sans, sans-serif",
        font_size          = 18,
    )
    return fig

def load_epochs(exec_type):
    file = os.path.join(outdir, f"{exec_type}.txt")

    df = txt2df([file], [
            r'pca_sigma *: *(?P<pca_sigma>[\d.e+\-]+)',
            r'sgd_sigma *: *(?P<sgd_sigma>[\d.e+\-]+)',
            r'eps *: *(?P<eps>[\d.e+\-]+)',
            r'delta *: *(?P<delta>[\d.e+\-]+)',
        ], [
            r'epoch=(?P<epoch>\d+) .*acc=(?P<accuracy>[\d.]+) .*eps=(?P<eps_consumed>[\d.]+) .*time=(?P<epoch_time>[\d.]+)s',
        ])

    return df

def load_summary(exec_type):
    file = os.path.join(outdir, f"{exec_type}.txt")

    df = txt2df([file], [
            r'pca_sigma *: *(?P<pca_sigma>[\d.e+\-]+)',
            r'sgd_sigma *: *(?P<sgd_sigma>[\d.e+\-]+)',
            r'eps *: *(?P<eps>[\d.e+\-]+)',
            r'delta *: *(?P<delta>[\d.e+\-]+)',
            r'Training done *\((?P<time>\d+\.?\d*) *s\)',
        ], [
            r'\[final\] .*acc=(?P<accuracy>[\d.]+) .*eps=(?P<eps_consumed>[\d.]+)',
        ])

    return df

def config_label(row):
    # return f"σ_pca={row['pca_sigma']:.0f}, σ_sgd={row['sgd_sigma']:.0f}, ε={row['eps']}"
    return f"(σ, σ_p) = ({row['sgd_sigma']:.0f}, {row['pca_sigma']:.0f})"

EXEC_TYPES = ["manual_dp", "privjail_normal", "privjail_local-isolation"]

def plot_training(exec_type):
    """Plot all configs for a single exec_type."""
    df = load_epochs(exec_type)
    if df.empty:
        print(f"No data for {exec_type}")
        return None

    configs = df.groupby(["pca_sigma", "sgd_sigma", "eps", "delta"]).first().reset_index()
    fig = base_fig()
    colors = [Colors.blue, Colors.green, Colors.red, Colors.purple, Colors.cyan, Colors.yellow]

    for i, (_, conf) in enumerate(configs.iterrows()):
        mask = (
            (df["pca_sigma"] == conf["pca_sigma"]) &
            (df["sgd_sigma"] == conf["sgd_sigma"]) &
            (df["eps"]       == conf["eps"]) &
            (df["delta"]     == conf["delta"])
        )
        sub = df[mask].sort_values("epoch")
        label = config_label(conf)
        color = colors[i % len(colors)]

        fig.add_trace(go.Scatter(
            x           = sub["epoch"] + 1,
            y           = sub["accuracy"],
            line_width  = linewidth,
            line_color  = color,
            name        = label,
            legendgroup = label,
        ), secondary_y=False)

        fig.add_trace(go.Bar(
            x            = sub["epoch"] + 1,
            y            = sub["eps_consumed"],
            marker_color = color,
            opacity      = 0.15,
            name         = label + " (ε)",
            legendgroup  = label,
            showlegend   = False,
        ), secondary_y=True)

    fig.update_xaxes(title_text="Epoch", rangemode="tozero")
    fig.update_yaxes(title_text="Test Accuracy", secondary_y=False)
    fig.update_yaxes(title_text="ε consumed", secondary_y=True)
    fig.update_yaxes(range=[0.8, 1.0], secondary_y=False)
    fig.update_yaxes(range=[0, 4], tickmode="sync", secondary_y=True)
    fig.update_layout(barmode="overlay")
    return fig

def get_configs():
    """Get unique (pca_sigma, sgd_sigma, eps, delta) configs from any available exec_type."""
    for et in EXEC_TYPES:
        df = load_epochs(et)
        if not df.empty:
            return df.groupby(["pca_sigma", "sgd_sigma", "eps", "delta"]).first().reset_index()
    return pd.DataFrame()

def plot_training_curve(conf):
    """Plot accuracy & ε-consumed curves for one config, overlaying all 3 methods."""
    fig = base_fig()

    for et in EXEC_TYPES:
        df = load_epochs(et)
        if df.empty:
            continue
        mask = (
            (df["pca_sigma"] == conf["pca_sigma"]) &
            (df["sgd_sigma"] == conf["sgd_sigma"]) &
            (df["eps"]       == conf["eps"]) &
            (df["delta"]     == conf["delta"])
        )
        sub = df[mask].sort_values("epoch")
        if sub.empty:
            continue
        tl = trace_looks[et]

        fig.add_trace(go.Scatter(
            x           = sub["epoch"] + 1,
            y           = sub["accuracy"],
            line_width  = linewidth,
            line_dash   = tl["dash"],
            line_color  = tl["color"],
            name        = tl["title"],
            legendrank  = tl["rank"],
            legendgroup = tl["title"],
        ), secondary_y=False)

        fig.add_trace(go.Bar(
            x            = sub["epoch"] + 1,
            y            = sub["eps_consumed"],
            marker_color = tl["color"],
            opacity      = 0.15,
            name         = tl["title"] + " (ε)",
            legendrank   = tl["rank"],
            legendgroup  = tl["title"],
            showlegend   = False,
        ), secondary_y=True)

    fig.add_shape(
        type="rect", layer="below",
        x0=0, x1=1, xref="x domain",
        y0=0, y1=conf["eps"], yref="y2",
        fillcolor="gray", opacity=0.08, line_width=0,
    )

    fig.update_xaxes(title_text="Epoch", rangemode="tozero")
    fig.update_yaxes(title_text="Test Accuracy", secondary_y=False)
    fig.update_yaxes(title_text="ε consumed", secondary_y=True)
    fig.update_yaxes(range=[0.8, 1.0], secondary_y=False)
    fig.update_yaxes(range=[0, 4], tickmode="sync", secondary_y=True)
    fig.update_layout(barmode="overlay", legend_traceorder="reversed")
    return fig

def plot_time_comparison():
    fig = base_fig()
    fig.update_xaxes(mirror=False)
    for et in EXEC_TYPES:
        ep = load_epochs(et)
        if ep.empty:
            continue
        stats = ep.groupby(["pca_sigma", "sgd_sigma"])["epoch_time"].agg(["mean", "std"]).reset_index()
        # recover config labels
        confs = ep.groupby(["pca_sigma", "sgd_sigma"]).first().reset_index()
        labels = [config_label(row) for _, row in confs.iterrows()]
        tl = trace_looks[et]
        fig.add_trace(go.Bar(
            x                    = labels,
            y                    = stats["mean"],
            error_y              = dict(type="data", array=stats["std"], visible=True),
            name                 = tl["title"],
            marker_color         = tl["color"],
            marker_pattern_shape = tl["pattern"],
            legendrank           = tl["rank"],
        ))

    fig.update_layout(barmode="group", legend_traceorder="reversed")
    fig.update_yaxes(title_text="Time (s/epoch)")
    return fig

def plot_time_for_config(conf):
    """Bar chart comparing time per epoch across methods for one config."""
    fig = base_fig()
    fig.update_layout(width=150, height=300)
    fig.update_xaxes(mirror=False, tickangle=-90)
    for et in EXEC_TYPES:
        ep = load_epochs(et)
        if ep.empty:
            continue
        mask = (
            (ep["pca_sigma"] == conf["pca_sigma"]) &
            (ep["sgd_sigma"] == conf["sgd_sigma"])
        )
        sub = ep[mask]
        if sub.empty:
            continue
        mean = sub["epoch_time"].mean()
        std = sub["epoch_time"].std(ddof=1)
        tl = trace_looks[et]
        fig.add_trace(go.Bar(
            x                    = [tl["title"]],
            y                    = [mean],
            error_y              = dict(type="data", array=[std], visible=True),
            name                 = tl["title"],
            marker_color         = tl["color"],
            marker_pattern_shape = tl["pattern"],
            legendrank           = tl["rank"],
            showlegend           = False,
        ))
    fig.update_yaxes(title_text="Time (s/epoch)")
    return fig

figs = [
    ("Manual DP", plot_training("manual_dp")),
    ("PrivJail (normal)", plot_training("privjail_normal")),
    ("PrivJail (isolation)", plot_training("privjail_local-isolation")),
]
configs = get_configs()
for _, conf in configs.iterrows():
    label = config_label(conf)
    figs.append((label, plot_training_curve(conf)))
for _, conf in configs.iterrows():
    label = config_label(conf)
    figs.append((f"Time: {label}", plot_time_for_config(conf)))
figs.append(("Time Comparison", plot_time_comparison()))
show_figures(figs)
