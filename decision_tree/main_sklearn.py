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
import sklearn.tree
import category_encoders as ce
import time
import json
import argparse

def train(max_depth=5):
    df_train = pd.read_csv("data/adult_train.csv")
    df_train = df_train.replace("?", pd.NA).dropna()

    with open("schema/adult.json") as f:
        domains = json.load(f)

    target_attr = "income"

    categorical_attrs = [attr for attr, domain in domains.items() if domain["type"] == "category" and attr != target_attr]
    ohe = ce.OneHotEncoder(cols=categorical_attrs)
    ohe.fit(df_train)

    df_train = ohe.transform(df_train)

    t0 = time.time()

    clf = sklearn.tree.DecisionTreeClassifier(max_depth=max_depth)
    clf.fit(df_train.drop(target_attr, axis=1), df_train[target_attr])

    t1 = time.time()

    print(f"Decision tree constructed ({t1 - t0:.6f} s).")

    return clf, ohe

def test(dtree):
    clf, ohe = dtree

    df_test = pd.read_csv("data/adult_test.csv")
    df_test = df_test.replace("?", pd.NA).dropna()

    df_test = ohe.transform(df_test)

    target_attr = "income"

    result = clf.predict(df_test.drop(target_attr, axis=1))
    correct_count = sum([ans == r for ans, r in zip(df_test[target_attr], result)])

    print(f"Accuracy: {correct_count / len(df_test):.6f} ({correct_count} / {len(df_test)})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    print("-" * 80)
    for k, v in vars(args).items():
        print(f"{k:12s}: {v}")
    print("-" * 80)

    if args.seed:
        np.random.seed(args.seed)

    dtree = train()

    test(dtree)
