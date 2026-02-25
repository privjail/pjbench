import os
import math
import html as html_lib
import tempfile
import webbrowser
import pandas as pd
from scripts.analysis_util import txt2df

resultsdir = os.path.join(os.path.dirname(__file__), "..", "results")

TARGET_EPS = [0.1, 1.0, 10.0]
MAX_SAMPLES = 5

METHODS = [
    ("manual_dp",                "Manual DP"),
    ("privjail_normal",          "PrivJail (normal)"),
    ("privjail_local-isolation", "PrivJail (isolation)"),
]

BENCHMARKS = [
    dict(
        name        = "DiffPID3",
        subdir      = "decision_tree",
        ctx         = [r'eps *: *(?P<eps>\d+\.?\d*)',
                       r'Decision tree constructed *\((?P<time>\d+\.?\d*) *s\)'],
        rows        = [r'Accuracy: *(?P<accuracy>\d+\.?\d*)'],
        metric      = "accuracy",
        metric_name = "Accuracy",
        scale       = 1,
    ),
    dict(
        name        = "Heatmap",
        subdir      = "drive_heatmap",
        ctx         = [r'eps *: *(?P<eps>[\d.e+\-]+)',
                       r'Heatmap generated *\((?P<time>\d+\.?\d*) *s\)'],
        rows        = [r'Total Variation Distance: *(?P<tvd>\d+\.?\d*)'],
        metric      = "tvd",
        metric_name = "TVD",
        scale       = 1,
    ),
    dict(
        name        = "AIM",
        subdir      = "aim",
        ctx         = [r'epsilon *: *(?P<eps>\d+\.?\d*)',
                       r'Data synthesis done *\((?P<time>\d+\.?\d*) *s\)'],
        rows        = [r'Average Error: *(?P<error>\d+\.?\d*)'],
        metric      = "error",
        metric_name = "Avg Error",
        scale       = 1,
        exec_map    = {"manual_dp": "original"},
    ),
]

def load(bench, method_key):
    exec_map = bench.get("exec_map", {})
    exec_type = exec_map.get(method_key, method_key)
    file = os.path.join(resultsdir, bench["subdir"], f"{exec_type}.txt")
    return txt2df([file], bench["ctx"], bench["rows"])

def find_eps(index, target):
    """Find closest eps value within 1% tolerance."""
    if index.empty:
        return None
    closest = min(index, key=lambda x: abs(x - target))
    if abs(closest - target) / max(abs(target), 1e-9) < 0.01:
        return closest
    return None

def _round_sigfig(mean, std, scale=1, sig=2):
    """Round mean and std based on std's significant figures. Returns (mean_str, std_str)."""
    m = mean * scale
    s = std * scale
    if not math.isfinite(s) or s == 0:
        return f"{m:.4g}", ""
    magnitude = math.floor(math.log10(abs(s)))
    decimals = sig - 1 - magnitude
    # Pre-round std to detect boundary crossing (e.g. 0.997 → 1.0)
    if decimals >= 0:
        s_check = round(s, decimals)
    else:
        factor = 10 ** (-decimals)
        s_check = round(s / factor) * factor
    if s_check != 0 and math.floor(math.log10(abs(s_check))) != magnitude:
        magnitude = math.floor(math.log10(abs(s_check)))
        decimals = sig - 1 - magnitude
    if decimals < 0:
        factor = 10 ** (-decimals)
        m_r = round(m / factor) * factor
        s_r = round(s / factor) * factor
        return f"{m_r:.0f}", f"{s_r:.0f}"
    else:
        m_r = round(m, decimals)
        s_r = round(s, decimals)
        return f"{m_r:.{decimals}f}", f"{s_r:.{decimals}f}"

def load_all():
    """Load and group data for all benchmarks/methods. Returns nested dict with mean/std."""
    data = {}
    for bench in BENCHMARKS:
        grouped = {}
        for method_key, method_label in METHODS:
            df = load(bench, method_key)
            if not df.empty:
                df = df.groupby("eps").tail(MAX_SAMPLES).reset_index(drop=True)
                grouped[method_label] = {
                    "mean":  df.groupby("eps").mean(),
                    "std":   df.groupby("eps").std(ddof=1),
                    "count": df.groupby("eps").size(),
                }
            else:
                grouped[method_label] = {
                    "mean":  pd.DataFrame(),
                    "std":   pd.DataFrame(),
                    "count": pd.Series(dtype=int),
                }
        data[bench["name"]] = grouped
    return data

ALL_DATA = load_all()

# ---------------------------------------------------------------------------
# Collect table cell data as (mean_str, std_str) tuples
# ---------------------------------------------------------------------------

def _collect_rows():
    """Return list of rows; each row = dict with bench, method, values.
    values is a list of (mean_str, std_str) tuples, 2 per ε (quality, time).
    """
    rows = []
    for bench in BENCHMARKS:
        for mi, (_, method_label) in enumerate(METHODS):
            g = ALL_DATA[bench["name"]][method_label]
            g_mean, g_std = g["mean"], g["std"]
            values = []
            for eps in TARGET_EPS:
                actual_eps = find_eps(g_mean.index, eps) if not g_mean.empty else None
                if actual_eps is not None:
                    values.append(_round_sigfig(
                        g_mean.loc[actual_eps, bench["metric"]],
                        g_std.loc[actual_eps, bench["metric"]],
                        scale=bench["scale"]))
                    values.append(_round_sigfig(
                        g_mean.loc[actual_eps, "time"],
                        g_std.loc[actual_eps, "time"]))
                else:
                    values.extend([("-", ""), ("-", "")])
            rows.append(dict(bench=bench if mi == 0 else None,
                             method=method_label, values=values))
    return rows

TABLE_ROWS = _collect_rows()
N_DATA_COLS = len(TARGET_EPS) * 2  # quality + time per ε

def _col_widths():
    """Compute max character widths of mean and std per data column."""
    mean_w = [0] * N_DATA_COLS
    std_w  = [0] * N_DATA_COLS
    for row in TABLE_ROWS:
        for ci, (m_s, s_s) in enumerate(row["values"]):
            mean_w[ci] = max(mean_w[ci], len(m_s))
            std_w[ci]  = max(std_w[ci],  len(s_s))
    return mean_w, std_w

COL_MEAN_W, COL_STD_W = _col_widths()

# ---------------------------------------------------------------------------
# HTML table (aligned with inline-block spans)
# ---------------------------------------------------------------------------

def build_html_table():
    h = []
    h.append('<table>')
    # header row 1: ε spanners
    h.append('<thead><tr>')
    h.append('<th rowspan="2">Benchmark</th><th rowspan="2">Method</th>')
    for eps in TARGET_EPS:
        h.append(f'<th colspan="2">&epsilon; = {eps}</th>')
    h.append('</tr>')
    # header row 2: Quality / Time
    h.append('<tr>')
    for _ in TARGET_EPS:
        h.append('<th>Quality</th><th>Time (s)</th>')
    h.append('</tr></thead>')

    h.append('<tbody>')
    for row in TABLE_ROWS:
        h.append('<tr>')
        if row["bench"] is not None:
            b = row["bench"]
            h.append(f'<td rowspan="{len(METHODS)}">'
                     f'{b["name"]}<br><small>(Quality: {b["metric_name"]})</small></td>')
        h.append(f'<td>{row["method"]}</td>')
        for ci, (m_s, s_s) in enumerate(row["values"]):
            mw = COL_MEAN_W[ci]
            sw = COL_STD_W[ci] + 1  # +1 for ± sign
            if s_s:
                cell = (f'<span class="m" style="min-width:{mw}ch">{m_s}</span>'
                        f'<span class="s" style="min-width:{sw}ch">&pm;{s_s}</span>')
            else:
                cell = m_s
            h.append(f'<td>{cell}</td>')
        h.append('</tr>')
    h.append('</tbody></table>')
    return '\n'.join(h)

def build_run_counts_html():
    """Build HTML text showing the number of runs per benchmark/method."""
    h = ['<h3>Number of runs</h3>', '<ul style="font-size:14px">']
    for bench in BENCHMARKS:
        for _, method_label in METHODS:
            counts = ALL_DATA[bench["name"]][method_label]["count"]
            if counts.empty:
                continue
            unique = counts.unique()
            if len(unique) == 1:
                h.append(f'<li>{bench["name"]} / {method_label}: n={unique[0]}</li>')
            else:
                parts = [f"&epsilon;={eps}: {c}" for eps, c in counts.items()]
                h.append(f'<li>{bench["name"]} / {method_label}: {", ".join(parts)}</li>')
    h.append('</ul>')
    return '\n'.join(h)

# ---------------------------------------------------------------------------
# Tabularray (aligned with r@{}l sub-columns)
# ---------------------------------------------------------------------------

def build_tabularray():
    n_m = len(METHODS)
    n_eps = len(TARGET_EPS)
    cols_per_eps = 4  # (Q_mean, Q_std, T_mean, T_std)
    colspec = "ll" + " r@{}l r@{}l" * n_eps
    n_data_rows = len(BENCHMARKS) * n_m
    last_row = 2 + n_data_rows

    # --- specification block ---
    spec = []
    spec.append(f"  colspec = {{{colspec}}},")
    spec.append("  row{1,2} = {font=\\bfseries},")
    spec.append(f"  hline{{1,{last_row + 1}}} = {{0.08em, solid}},")
    spec.append("  hline{3} = {0.04em, solid},")
    # ε spanner underlines with gaps between groups
    for i in range(n_eps):
        a = 3 + i * cols_per_eps
        b = a + cols_per_eps - 1
        for c in range(a, b + 1):
            trim = []
            if c == a and i > 0:
                trim.append("leftpos=-1")
            if c == b and i < n_eps - 1:
                trim.append("rightpos=-1")
            opts = f"0.03em, {', '.join(trim)}" if trim else "0.03em"
            spec.append(f"  hline{{2}} = {{{c}}}{{{opts}}},")
    spec.append("  rowsep = 2pt,")
    for bi in range(1, len(BENCHMARKS)):
        row = 3 + bi * n_m
        spec.append(f"  hline{{{row}}} = {{0.03em, solid}},")

    lines = []
    lines.append("\\begin{tblr}{")
    lines.extend(spec)
    lines.append("}")

    # Row 1: ε spanners
    spanner = []
    for eps in TARGET_EPS:
        spanner.append(f"\\SetCell[c={cols_per_eps}]{{c}} $\\epsilon = {eps}$")
        spanner.extend([""] * (cols_per_eps - 1))
    lines.append(" & ".join(["", ""] + spanner) + " \\\\")

    # Row 2: Quality / Time (each spanning 2 sub-columns)
    header = ["Benchmark", "Method"]
    for _ in TARGET_EPS:
        header += ["\\SetCell[c=2]{c} Quality", "",
                   "\\SetCell[c=2]{c} Time (s)", ""]
    lines.append(" & ".join(header) + " \\\\")

    # Data rows
    for bench in BENCHMARKS:
        metric_name = bench["metric_name"].replace("%", "\\%")
        for mi, (_, method_label) in enumerate(METHODS):
            cells = []
            if mi == 0:
                label = f"{bench['name']} \\\\ {{\\scriptsize (Quality: {metric_name})}}"
                cells.append(f"\\SetCell[r={n_m}]{{l}} {{{label}}}")
            else:
                cells.append("")
            cells.append(method_label)

            g = ALL_DATA[bench["name"]][method_label]
            g_mean, g_std = g["mean"], g["std"]
            for eps in TARGET_EPS:
                actual_eps = find_eps(g_mean.index, eps) if not g_mean.empty else None
                if actual_eps is not None:
                    # Quality
                    m_s, s_s = _round_sigfig(
                        g_mean.loc[actual_eps, bench["metric"]],
                        g_std.loc[actual_eps, bench["metric"]],
                        scale=bench["scale"])
                    cells.append(m_s)
                    cells.append(f"{{\\scriptsize\\color{{gray}} $\\pm${s_s}}}" if s_s else "")
                    # Time
                    m_s, s_s = _round_sigfig(
                        g_mean.loc[actual_eps, "time"],
                        g_std.loc[actual_eps, "time"])
                    cells.append(m_s)
                    cells.append(f"{{\\scriptsize\\color{{gray}} $\\pm${s_s}}}" if s_s else "")
                else:
                    cells.extend(["-", "", "-", ""])
            lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\end{tblr}")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# Tabular LaTeX (via pandas, non-aligned fallback)
# ---------------------------------------------------------------------------

def fmt_latex(mean, std, scale=1, pm="$\\pm$"):
    m_s, s_s = _round_sigfig(mean, std, scale)
    if not s_s:
        return m_s
    return f"{m_s}{{\\scriptsize\\color{{gray}} {pm}{s_s}}}"

def build_dataframe(eps_fmt, bench_fmt, val_fmt=fmt_latex):
    rows = []
    for bench in BENCHMARKS:
        for mi, (_, method_label) in enumerate(METHODS):
            row = {
                ("", "Benchmark"): bench_fmt(bench) if mi == 0 else "",
                ("", "Method"): method_label,
            }
            g = ALL_DATA[bench["name"]][method_label]
            g_mean, g_std = g["mean"], g["std"]
            for eps in TARGET_EPS:
                actual_eps = find_eps(g_mean.index, eps) if not g_mean.empty else None
                label = eps_fmt(eps)
                if actual_eps is not None:
                    row[(label, "Quality")] = val_fmt(
                        g_mean.loc[actual_eps, bench["metric"]],
                        g_std.loc[actual_eps, bench["metric"]],
                        scale=bench["scale"])
                    row[(label, "Time (s)")] = val_fmt(
                        g_mean.loc[actual_eps, "time"],
                        g_std.loc[actual_eps, "time"])
                else:
                    row[(label, "Quality")] = "-"
                    row[(label, "Time (s)")] = "-"
            rows.append(row)
    df = pd.DataFrame(rows)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df

# ---------------------------------------------------------------------------
# Build outputs
# ---------------------------------------------------------------------------

tblr_src = build_tabularray()
table_html = build_html_table()
run_counts_html = build_run_counts_html()

df_latex = build_dataframe(
    eps_fmt=lambda e: f"$\\epsilon = {e}$",
    bench_fmt=lambda b: f"\\multirow{{{len(METHODS)}}}{{*}}{{\\makecell[l]{{{b['name']} \\\\ {{\\scriptsize (Quality: {b['metric_name']})}}}}}}",
)
df_latex = df_latex.replace({r"%": r"\%"}, regex=True)
latex_src = df_latex.to_latex(index=False, multicolumn_format="c", escape=False)
n_non_spanner = 2
cmidrules = " ".join(
    f"\\cmidrule(lr){{{n_non_spanner + 1 + i*2}-{n_non_spanner + 2 + i*2}}}"
    for i in range(len(TARGET_EPS))
)
latex_src = latex_src.replace(
    " \\\\\n" + df_latex.columns.get_level_values(1)[0],
    " \\\\\n" + cmidrules + "\n" + df_latex.columns.get_level_values(1)[0],
    1,
)

latex_escaped = html_lib.escape(latex_src)
tblr_escaped = html_lib.escape(tblr_src)

page = f"""\
<html><head><meta charset="utf-8">
<style>
body {{ font-family: system-ui, sans-serif; margin: 2em; }}
table {{ border-collapse: collapse; font-variant-numeric: tabular-nums; }}
th, td {{ border: 1px solid #ccc; padding: 6px 12px; text-align: right; white-space: nowrap; }}
th {{ background: #f5f5f5; }}
td .m {{ display: inline-block; text-align: right; }}
td .s {{ display: inline-block; text-align: left; color: #888; font-size: 0.85em; }}
pre {{ background: #f5f5f5; padding: 1em; border: 1px solid #ddd;
       overflow-x: auto; font-size: 13px; }}
button {{ margin-bottom: 0.5em; cursor: pointer; }}
</style>
</head><body>
{table_html}
{run_counts_html}
<h3>LaTeX (tabularray)</h3>
<button onclick="navigator.clipboard.writeText(document.getElementById('tblr').textContent)">
Copy to clipboard</button>
<pre id="tblr"><code>{tblr_escaped}</code></pre>
<h3>LaTeX (tabular)</h3>
<button onclick="navigator.clipboard.writeText(document.getElementById('latex').textContent)">
Copy to clipboard</button>
<pre id="latex"><code>{latex_escaped}</code></pre>
</body></html>"""

with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
    f.write(page)
    webbrowser.open(f"file://{f.name}")
