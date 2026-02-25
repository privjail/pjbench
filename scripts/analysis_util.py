import re
import tempfile
import warnings
import webbrowser
import pandas as pd
import plotly.io as pio

# https://personal.sron.nl/~pault/
class Colors:
    blue   = "#4477AA"
    cyan   = "#66CCEE"
    green  = "#228833"
    yellow = "#CCBB44"
    red    = "#EE6677"
    purple = "#AA3377"
    grey   = "#BBBBBB"

def show_figures(figs):
    """
    figs: list of (title, fig) tuples.
    Renders all figures into a single HTML file and opens it in the browser.
    """
    figs = [(t, f) for t, f in figs if f is not None]
    parts = []
    for i, (title, fig) in enumerate(figs):
        include_plotlyjs = "cdn" if i == 0 else False
        html_fragment = pio.to_html(
            fig, full_html=False, include_plotlyjs=include_plotlyjs,
            config=dict(toImageButtonOptions=dict(format="svg")),
        )
        parts.append(f"<h2>{title}</h2>\n{html_fragment}")
    html = f"<html><head><meta charset='utf-8'></head><body>{''.join(parts)}</body></html>"
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(html)
        webbrowser.open(f"file://{f.name}")

def infer_col_dtype(col):
    """
    See https://stackoverflow.com/questions/35003138/python-pandas-inferring-column-datatypes/48269724
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if col.dtype == "object":
            try:
                return pd.to_numeric(col.dropna().unique()).dtype
            except:
                try:
                    return pd.to_datetime(col.dropna().unique()).dtype
                except:
                    try:
                        return pd.to_timedelta(col.dropna().unique()).dtype
                    except:
                        return "object"
        else:
            return col.dtype

def infer_dtypes(df):
    dtype_dict = {col: infer_col_dtype(df[col]) for col in df.columns}
    return df.astype(dtype=dtype_dict)

def txt2df(files, ctx_regex_patterns, row_regex_patterns):
    ctx_regexes = [re.compile(r) for r in ctx_regex_patterns]
    row_regexes = [re.compile(r) for r in row_regex_patterns]
    rows = []
    for file in files:
        if isinstance(file, tuple):
            filename, ctx = file
        else:
            filename = file
            ctx = dict()
        try:
            with open(filename, "r") as f:
                count = 0
                for line in f:
                    for r in ctx_regexes:
                        m = r.search(line)
                        if m:
                            ctx.update(m.groupdict())
                    for r in row_regexes:
                        m = r.search(line)
                        if m:
                            rows.append(dict(ctx, **m.groupdict(), index = count))
                            count = count + 1
        except FileNotFoundError:
            print("Warning: File '{}' not found.".format(filename))
    return infer_dtypes(pd.DataFrame(rows))
