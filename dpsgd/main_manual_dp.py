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
import math
import time
from pathlib import Path

import numpy as np

def load_mnist_data():
    train_data_path = Path("data/mnist/train.npz")
    train_schema_path = Path("schema/mnist.json")
    test_data_path = Path("data/mnist/test.npz")

    if not train_data_path.exists() or not test_data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {train_data_path} / {test_data_path}. Run: uv run python download_mnist.py"
        )

    train = np.load(train_data_path)
    test = np.load(test_data_path)
    n = int(train["n"])
    return train["x"], train["y"], test["x"], test["y"], n

def add_gaussian_noise(rng, x, std):
    return x + rng.normal(0.0, std, size=x.shape).astype(x.dtype, copy=False)

def l2_clip(g, clip_norm):
    if g.ndim < 2:
        raise ValueError("g must have shape (B, ...).")
    b = g.shape[0]
    if b == 0:
        return g
    flat_dim = int(np.prod(g.shape[1:]))
    flat = g.reshape(b, flat_dim)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    scales = np.minimum(1.0, clip_norm / (norms + 1e-12))
    return (flat * scales).reshape(g.shape)

def normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def poisson_sample(rng, x, y, q):
    mask = rng.random(x.shape[0]) < q
    return x[mask], y[mask]

def fit_dp_pca(rng, x, k, sigma):
    x_norm = normalize(x)
    cov = x_norm.T @ x_norm
    cov = add_gaussian_noise(rng, cov, std=sigma)
    cov = 0.5 * (cov + cov.T)
    _, vecs = np.linalg.eigh(cov)
    return vecs[:, -k:][:, ::-1]

def pca_transform(x, components):
    return x @ components

def relu(x):
    return np.maximum(x, 0.0)

def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def init_params(rng, in_dim, hidden_dim, out_dim):
    w1 = rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, hidden_dim))
    w2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, out_dim))
    return {"w1": w1, "w2": w2}

def forward(params, x):
    w1, w2 = params["w1"], params["w2"]
    z1 = x @ w1
    h1 = relu(z1)
    logits = h1 @ w2
    probs = softmax(logits)
    return {"z1": z1, "h1": h1}, probs

def backward(rng, params, x, y, activations, probs, clip_norm, sigma):
    z1, h1 = activations["z1"], activations["h1"]
    w1, w2 = params["w1"], params["w2"]

    # Per-example backprop signals (not averaged).
    delta2 = probs.copy()
    delta2 -= np.eye(delta2.shape[1])[y]
    delta1 = (delta2 @ w2.T) * (z1 > 0.0)

    # Per-example weight gradients (outer products).
    # gw1: (B, in_dim, hidden_dim), gw2: (B, hidden_dim, out_dim)
    gw1 = x[:, :, None] * delta1[:, None, :]
    gw2 = h1[:, :, None] * delta2[:, None, :]

    # Flatten, concatenate, global clip with l2_clip(), then sum and add noise once.
    gw1_flat = gw1.reshape(gw1.shape[0], -1)
    gw2_flat = gw2.reshape(gw2.shape[0], -1)
    g = np.concatenate([gw1_flat, gw2_flat], axis=1)
    g = l2_clip(g, clip_norm=clip_norm)

    gsum = g.sum(axis=0)
    gsum = add_gaussian_noise(rng, gsum, std=sigma * clip_norm)

    w1_size = int(np.prod(w1.shape))
    w1_sum = gsum[:w1_size].reshape(w1.shape)
    w2_sum = gsum[w1_size : w1_size + int(np.prod(w2.shape))].reshape(w2.shape)

    return {"w1": w1_sum, "w2": w2_sum}

def update_params(params, grad_sums, lot_size, lr):
    return {k: v - lr * grad_sums[k] / lot_size for k, v in params.items()}

def vary_learning_rate(start, end, saturate_epochs, epoch):
    if saturate_epochs <= 0:
        return start
    step = (start - end) / float(saturate_epochs - 1)
    if epoch < saturate_epochs:
        return start - step * epoch
    return end

def _logsumexp(log_terms):
    m = max(log_terms)
    return m + math.log(sum(math.exp(t - m) for t in log_terms))

def rdp_subsampled_gaussian(q, sigma, alpha):
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)

    terms = []
    for k in range(alpha + 1):
        # log( C(alpha,k) * q^k * (1-q)^(alpha-k) * exp(k(k-1)/(2sigma^2)) )
        log_binom = math.log(math.comb(alpha, k))
        log_p = k * log_q + (alpha - k) * log_1mq
        log_e = (k * (k - 1)) * inv_2sig2
        terms.append(log_binom + log_p + log_e)

    return _logsumexp(terms) / float(alpha - 1)

def rdp_gaussian(sigma, alpha):
    return alpha / (2.0 * sigma * sigma)

def eps_from_rdp(rdp, delta):
    log_1_delta = math.log(1.0 / delta)
    best_eps = float("inf")
    best_alpha = -1
    for a, r in rdp.items():
        eps = r + log_1_delta / float(a - 1)
        if eps < best_eps:
            best_eps = eps
            best_alpha = a
    return best_eps, best_alpha

def loss_acc_from_probs(probs, y):
    p = np.choose(y, probs.T)
    loss = float(-np.mean(np.log(p + 1e-12)))
    acc = float(np.mean(probs.argmax(axis=1) == y))
    return loss, acc

def evaluate(params, x, y, batch_size=2048):
    losses = []
    accs = []
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        _, probs = forward(params, xb)
        loss, acc = loss_acc_from_probs(probs, yb)
        losses.append(loss)
        accs.append(acc)
    return float(np.mean(losses)), float(np.mean(accs))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--hidden-dim", type=int, default=1000)
    p.add_argument("--pca-dim", type=int, default=60)

    p.add_argument("--num-steps", type=int, default=10000)
    p.add_argument("--lot-size", type=int, default=600)
    p.add_argument("--lr-begin", type=float, default=0.1)
    p.add_argument("--lr-end", type=float, default=0.052)
    p.add_argument("--lr-decay-epochs", type=int, default=10)

    p.add_argument("--clip-norm", type=float, default=4.0)
    p.add_argument("--pca-sigma", type=float, default=16.0)
    p.add_argument("--sgd-sigma", type=float, default=8.0)
    p.add_argument("--eps", type=float, default=2.0)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--rdp-orders", type=str, default="2,3,4,5,6,7,8,9,10,12,14,16,20,24,32,48,64,96,128")

    args = p.parse_args()

    print("-" * 80)
    for k, v in vars(args).items():
        print(f"{k:18s}: {v}")
    print("-" * 80)

    rng = np.random.default_rng(args.seed)

    x_train, y_train, x_test, y_test, n = load_mnist_data()
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)
    x_train = x_train / 255.0
    x_test = x_test / 255.0

    t0 = time.time()

    if args.pca_dim > 0:
        components = fit_dp_pca(rng, x_train, args.pca_dim, sigma=args.pca_sigma)
        x_train = pca_transform(x_train, components)
        x_test = pca_transform(x_test, components)

    params = init_params(rng, x_train.shape[1], args.hidden_dim, 10)

    if args.lot_size < 1:
        raise ValueError("--lot-size must be >= 1")
    q = min(1.0, args.lot_size / float(n))
    lots_per_epoch = max(1.0, n / float(args.lot_size))

    orders = [int(s) for s in args.rdp_orders.split(",") if s.strip()]
    if any(a < 2 for a in orders):
        raise ValueError("--rdp-orders must be integers >= 2")
    rdp_total = {a: 0.0 for a in orders}
    per_step_rdp = {a: rdp_subsampled_gaussian(q=q, sigma=args.sgd_sigma, alpha=a) for a in orders}
    if args.pca_dim > 0:
        for a in orders:
            rdp_total[a] += rdp_gaussian(sigma=args.pca_sigma, alpha=a)

    test_loss, test_acc = evaluate(params, x_test, y_test)
    eps, _ = eps_from_rdp(rdp_total, delta=args.delta)
    print(f"[init] loss={test_loss:.4f} acc={test_acc:.4f} eps={eps:.4f}")

    t_epoch = time.time()
    for step in range(1, args.num_steps + 1):
        epoch = int((step - 1) // lots_per_epoch)
        lr = vary_learning_rate(args.lr_begin, args.lr_end, args.lr_decay_epochs, epoch)

        for a in orders:
            rdp_total[a] += per_step_rdp[a]

        eps, _ = eps_from_rdp(rdp_total, delta=args.delta)
        if eps > args.eps:
            print("Budget exceeded.")
            break

        x_lot, y_lot = poisson_sample(rng, x_train, y_train, q)
        activations, probs = forward(params, x_lot)
        grad_sums = backward(rng, params, x_lot, y_lot, activations, probs, args.clip_norm, args.sgd_sigma)
        params = update_params(params, grad_sums, args.lot_size, lr)

        next_epoch = int(step // lots_per_epoch)
        is_epoch_end = (next_epoch != epoch) or (step == args.num_steps)
        if is_epoch_end:
            t_now = time.time()
            test_loss, test_acc = evaluate(params, x_test, y_test)
            print(f"epoch={epoch:03d} step={step:05d} loss={test_loss:.4f} acc={test_acc:.4f} eps={eps:.4f} time={t_now - t_epoch:.1f}s")
            t_epoch = time.time()

    t1 = time.time()
    test_loss, test_acc = evaluate(params, x_test, y_test)
    eps, _ = eps_from_rdp(rdp_total, delta=args.delta)
    print(f"Training done ({t1 - t0:.6f} s).")
    print(f"[final] loss={test_loss:.4f} acc={test_acc:.4f} eps={eps:.4f}")

if __name__ == "__main__":
    main()
