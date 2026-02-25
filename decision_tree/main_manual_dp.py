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

import numpy as np
import pandas as pd
import time
import copy
import json
import argparse

def calc_gain(df, split_attr, target_attr):
    s = 0
    for category, df_child in df.groupby(split_attr, observed=False):
        s += df_child[target_attr].value_counts(sort=False).max()
    return s

def exponential_mechanism(scores, sensitivity, epsilon):
    exponents = [epsilon * s / sensitivity / 2 for s in scores]
    M = np.max(exponents) # to prevent too small or large values (-> 0 or inf)
    p = [np.exp(x - M) for x in exponents]
    p /= sum(p)
    return np.random.choice(len(scores), p=p)

def noisy_count(df, eps):
    return max(0, len(df) + np.random.laplace(scale=1/eps))

def best_split(df, attributes, target_attr, eps):
    attrs = list(attributes.keys())
    gains = [calc_gain(df, attr, target_attr) for attr in attrs]
    best_attr_index = exponential_mechanism(gains, 2, eps)
    return attrs[best_attr_index]

def build_decision_tree(df, attributes, target_attr, max_depth, eps):
    t = max([len(domain["categories"]) for attr, domain in attributes.items()])
    n_classes = 2
    n_rows = noisy_count(df, eps)

    if len(attributes) == 0 or max_depth == 0 or n_rows / (t * n_classes) < (2 ** 0.5) / eps:
        class_counts = {c: noisy_count(df_c, eps) for c, df_c in df.groupby(target_attr, observed=False)}
        return max(class_counts, key=class_counts.get)

    best_attr = best_split(df, attributes, target_attr, eps)

    child_nodes = []
    for category, df_child in df.groupby(best_attr, observed=False):
        child_node = build_decision_tree(df_child, {a: v for a, v in attributes.items() if a != best_attr}, target_attr, max_depth - 1, eps)
        child_nodes.append(dict(category=category, child=child_node))

    return dict(attr=best_attr, children=child_nodes)

def make_bins(ser, vmin, vmax, n_bins):
    delta = (vmax - vmin) / n_bins
    bins = [vmin + i * delta for i in range(n_bins + 1)]
    labels = [vmin + i * delta / 2 for i in range(n_bins)]

    return pd.cut(ser, bins=bins, labels=labels, right=False, include_lowest=True), labels

def train(max_depth=5, n_bins=20, eps=1.0):
    df_train = pd.read_csv("data/adult_train.csv")
    df_train = df_train.replace("?", pd.NA).dropna()

    with open("schema/adult.json") as f:
        domains = json.load(f)

    original_domains = copy.deepcopy(domains)

    for attr, domain in domains.items():
        if domain["type"] == "Int64":
            vmin, vmax = domain["range"]
            df_train[attr], labels = make_bins(df_train[attr], vmin, vmax, n_bins)
            domain["categories"] = labels
            domain["type"] = "category"

    df_train = df_train.astype("category")

    target_attr = "income"
    attributes = {attr: domain for attr, domain in domains.items() if attr != target_attr}

    t0 = time.time()

    eps_each = eps / (2 * (max_depth + 1))
    dtree = build_decision_tree(df_train, attributes, target_attr, max_depth, eps_each)

    t1 = time.time()

    print(f"Decision tree constructed ({t1 - t0:.6f} s).")

    return dict(n_bins=n_bins, domains=original_domains, tree=dtree)

def classify(dtree, row):
    if type(dtree) is str:
        return dtree

    for child_node in dtree["children"]:
        if child_node["category"] == row[dtree["attr"]]:
            return classify(child_node["child"], row)

    raise Exception

def test(dtree):
    df_test = pd.read_csv("data/adult_test.csv")
    df_test = df_test.replace("?", np.nan).dropna()

    n_bins = dtree["n_bins"]

    for attr, domain in dtree["domains"].items():
        if domain["type"] == "Int64":
            vmin, vmax = domain["range"]
            df_test[attr], labels = make_bins(df_test[attr], vmin, vmax, n_bins)

    correct_count = 0
    for i, row in df_test.iterrows():
        ans = row["income"]
        result = classify(dtree["tree"], row.drop("income"))
        correct_count += (ans == result)

    print(f"Accuracy: {correct_count / len(df_test):.6f} ({correct_count} / {len(df_test)})")

def tree_stats(dtree, depth=1):
    if type(dtree) is str:
        return (1, 1, depth)

    node_count = 1
    leaf_count = 0
    max_depth = depth

    for child_node in dtree["children"]:
        nc, lc, d = tree_stats(child_node["child"], depth + 1)
        node_count += nc
        leaf_count += lc
        max_depth = max(d, max_depth)

    return node_count, leaf_count, max_depth

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eps", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    print("-" * 80)
    for k, v in vars(args).items():
        print(f"{k:12s}: {v}")
    print("-" * 80)

    if args.seed:
        np.random.seed(args.seed)

    dtree = train(eps=args.eps)

    # import pprint
    # pprint.pprint(dtree)

    node_count, leaf_count, depth = tree_stats(dtree["tree"])
    print(f"node count: {node_count}, leaf count: {leaf_count}, depth: {depth}")

    test(dtree)
