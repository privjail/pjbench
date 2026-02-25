# Copyright 2026 TOYOTA MOTOR CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import time
import numpy as np
import pandas as pd

import privjail as pj
import privjail.pandas as ppd

from bokeh.plotting import figure, show
from bokeh.models import LogColorMapper, ColorBar, LogTicker
from bokeh.palettes import Magma256

# LAT_MIN, LAT_MAX = 39.5, 40.5
# LON_MIN, LON_MAX = 116.0, 117.0
LAT_MIN, LAT_MAX = 39.7, 40.2
LON_MIN, LON_MAX = 116.2, 116.7

def main(args):
    df = ppd.read_csv("data/tdrive.csv", "schema/tdrive.json")

    print("Dataset loaded.")

    t0 = time.time()

    G = args.grid_size

    # binning for lat, lon
    lat_bins = np.arange(np.floor(LAT_MIN / G), np.floor(LAT_MAX / G) + 1) * G
    df["lat_bin"] = ppd.cut(df["latitude"], bins=list(lat_bins), labels=list(lat_bins[:-1]))

    lon_bins = np.arange(np.floor(LON_MIN / G), np.floor(LON_MAX / G) + 1) * G
    df["lon_bin"] = ppd.cut(df["longitude"], bins=list(lon_bins), labels=list(lon_bins[:-1]))

    df = df.dropna()

    print("Binning done.")

    # bound user contribution
    df = df.sample(frac=1).groupby("taxi_id").head(args.max_freq)

    print("User contribution bounded.")

    # groupby-count
    counts = df.groupby(["lat_bin", "lon_bin"]).size()
    print("Counts calculated.")

    # add noise
    noisy_counts = counts.reveal(eps=args.eps)
    print("Counts revealed.")

    t1 = time.time()

    print()
    print(f"Heatmap generated ({t1 - t0:.6f} s).")

    evaluate(noisy_counts, lat_bins, lon_bins)

    if args.visualize:
        visualize(noisy_counts)

    print()
    for source, (_approx, (eps, delta)) in pj.budgets_spent().items():
        assert delta == 0.0
        print(f"Consumed privacy budget ({source}): eps={eps:.3g}")

def evaluate(noisy_counts, lat_bins, lon_bins):
    df = pd.read_csv("data/tdrive.csv")

    df["lat_bin"] = pd.cut(df["latitude"], bins=list(lat_bins), labels=list(lat_bins[:-1]))
    df["lon_bin"] = pd.cut(df["longitude"], bins=list(lon_bins), labels=list(lon_bins[:-1]))
    df = df.dropna()

    true_counts = df.groupby(["lat_bin", "lon_bin"], observed=False).size()

    true = true_counts.values.astype(float)
    noisy = noisy_counts.values.astype(float)

    # Cosine Similarity
    cos_sim = np.dot(true, noisy) / (np.linalg.norm(true) * np.linalg.norm(noisy))

    # Total Variation Distance
    true_dist = true / true.sum()
    noisy_clipped = np.clip(noisy, 0, None)
    noisy_dist = noisy_clipped / noisy_clipped.sum()
    tvd = np.abs(true_dist - noisy_dist).sum() / 2

    print()
    print(f"Cosine Similarity: {cos_sim:.6f}")
    print(f"Total Variation Distance: {tvd:.6f}")

def visualize(ser):
    df = ser.reset_index(name="count")

    counts_2d = df.pivot(index="lat_bin", columns="lon_bin", values="count").values

    mapper = LogColorMapper(palette=Magma256, low=1, high=counts_2d.max())

    p = figure(
        title="Traffic Density Heatmap",
        x_axis_label="Longitude",
        y_axis_label="Latitude",
        x_range=(LON_MIN, LON_MAX),
        y_range=(LAT_MIN, LAT_MAX),
        frame_width=800,
        frame_height=800,
        toolbar_location="above",
    )

    p.image(
        image=[counts_2d],
        x=LON_MIN,
        y=LAT_MIN,
        dw=LON_MAX - LON_MIN,
        dh=LAT_MAX - LAT_MIN,
        color_mapper=mapper
    )

    color_bar = ColorBar(
        color_mapper=mapper,
        ticker=LogTicker(),
        label_standoff=12,
        border_line_color=None,
        location=(0, 0)
    )

    p.add_layout(color_bar, 'right')

    show(p)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", action="store_true")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=12345)
    parser.add_argument("--eps", type=float, default=2.0)
    parser.add_argument("--max-freq", type=int, default=4)
    parser.add_argument("--grid-size", type=float, default=0.004)
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    print("-" * 80)
    for k, v in vars(args).items():
        print(f"{k:12s}: {v}")
    print("-" * 80)

    if args.remote:
        pj.connect(args.host, args.port)

    main(args)
