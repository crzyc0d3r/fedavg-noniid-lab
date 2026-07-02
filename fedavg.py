"""Federated averaging (FedAvg) from scratch, with IID vs non-IID clients.

The federated learning recipe:
  1. the server dispatches the current global model to every client;
  2. each client trains locally on its own private data (which never
     leaves the device);
  3. clients send their updated weights back;
  4. the server aggregates them (weighted by client sample counts) into
     a new global model, and the round repeats.

The catch this lab makes visible: client datasets are *not* uniform
samples of the population -- one user's photos are mostly pets, another's
mostly cars. We simulate that skew by partitioning the classes of the
sklearn digits dataset across clients with a Dirichlet(alpha)
distribution: small alpha => each client sees only a few classes.
FedAvg still converges, but slower and noisier than with IID clients,
because local updates pull the model toward each client's biased
distribution before averaging.

Usage:
    python fedavg.py                       # centralized vs IID vs non-IID
    python fedavg.py --rounds 50 --alpha 0.05 --clients 20
    python fedavg.py --plot                # also save fedavg_accuracy.png

Model: multinomial logistic regression in numpy (small enough to
"train on-device"), on sklearn's bundled digits dataset -- no downloads.
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------ the model


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def init_model(n_features: int, n_classes: int) -> dict:
    return {"W": np.zeros((n_features, n_classes)), "b": np.zeros(n_classes)}


def local_train(params: dict, X, y, epochs, lr, batch_size, rng, l2=1e-4) -> dict:
    """Mini-batch SGD starting from the global weights (client side)."""
    W, b = params["W"].copy(), params["b"].copy()
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            Xb, yb = X[idx], y[idx]
            P = _softmax(Xb @ W + b)
            P[np.arange(len(idx)), yb] -= 1.0
            W -= lr * (Xb.T @ P / len(idx) + l2 * W)
            b -= lr * P.mean(axis=0)
    return {"W": W, "b": b}


def fedavg(updates: list, sizes: list) -> dict:
    """Server-side aggregation: average weighted by client sample count."""
    total = float(sum(sizes))
    return {key: sum(u[key] * (s / total) for u, s in zip(updates, sizes))
            for key in updates[0]}


def accuracy(params: dict, X, y) -> float:
    pred = (X @ params["W"] + params["b"]).argmax(axis=1)
    return float((pred == y).mean())


# ------------------------------------------------------- data partitions


def iid_partition(y, n_clients, rng) -> list:
    idx = rng.permutation(len(y))
    return [part.tolist() for part in np.array_split(idx, n_clients)]


def dirichlet_partition(y, n_clients, alpha, rng, min_size=10) -> list:
    """Skewed, privacy-realistic split: for each class, spread its samples
    across clients with Dirichlet(alpha) proportions. Small alpha means
    each client's data is dominated by a handful of classes."""
    n_classes = int(y.max()) + 1
    for _ in range(200):  # retry until every client has enough samples
        parts = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            class_idx = np.where(y == c)[0]
            rng.shuffle(class_idx)
            props = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(props) * len(class_idx)).astype(int)[:-1]
            for client, chunk in enumerate(np.split(class_idx, cuts)):
                parts[client].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return parts
    raise RuntimeError("could not build a partition; raise alpha or min_size")


def class_histogram(y, parts, n_classes) -> str:
    lines = []
    for i, p in enumerate(parts):
        counts = np.bincount(y[p], minlength=n_classes)
        lines.append(f"  client {i}: n={len(p):>4}  classes=" +
                     " ".join(f"{c:>3}" for c in counts))
    return "\n".join(lines)


# ----------------------------------------------------------- experiments


def run_federated(parts, Xtr, ytr, Xte, yte, rounds, local_epochs, lr,
                  batch_size, seed) -> list:
    rng = np.random.default_rng(seed)
    global_model = init_model(Xtr.shape[1], int(ytr.max()) + 1)
    history = []
    for _ in range(rounds):
        updates, sizes = [], []
        for p in parts:  # each client trains on data that never leaves it
            updates.append(local_train(global_model, Xtr[p], ytr[p],
                                       local_epochs, lr, batch_size, rng))
            sizes.append(len(p))
        global_model = fedavg(updates, sizes)
        history.append(accuracy(global_model, Xte, yte))
    return history


def run_centralized(Xtr, ytr, Xte, yte, rounds, local_epochs, lr,
                    batch_size, seed) -> list:
    rng = np.random.default_rng(seed)
    model = init_model(Xtr.shape[1], int(ytr.max()) + 1)
    history = []
    for _ in range(rounds):
        model = local_train(model, Xtr, ytr, local_epochs, lr, batch_size, rng)
        history.append(accuracy(model, Xte, yte))
    return history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.1,
                    help="Dirichlet concentration for the non-IID split")
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                          random_state=args.seed, stratify=y)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    rng = np.random.default_rng(args.seed)

    iid_parts = iid_partition(ytr, args.clients, rng)
    skew_parts = dirichlet_partition(ytr, args.clients, args.alpha, rng)
    print(f"non-IID split (Dirichlet alpha={args.alpha}) -- per-client class "
          f"counts:")
    print(class_histogram(ytr, skew_parts, int(y.max()) + 1))
    print()

    runs = {
        "centralized (all data pooled)": run_centralized(
            Xtr, ytr, Xte, yte, args.rounds, args.local_epochs, args.lr,
            args.batch_size, args.seed),
        "FedAvg, IID clients": run_federated(
            iid_parts, Xtr, ytr, Xte, yte, args.rounds, args.local_epochs,
            args.lr, args.batch_size, args.seed),
        f"FedAvg, non-IID (alpha={args.alpha})": run_federated(
            skew_parts, Xtr, ytr, Xte, yte, args.rounds, args.local_epochs,
            args.lr, args.batch_size, args.seed),
    }

    print(f"{'round':>5}  " + "  ".join(f"{k:>32}" for k in runs))
    step = max(args.rounds // 10, 1)
    for r in range(step - 1, args.rounds, step):
        print(f"{r + 1:>5}  " + "  ".join(f"{h[r]:>32.3f}" for h in runs.values()))
    print("\nfinal test accuracy:")
    for name, hist in runs.items():
        print(f"  {name:<36} {hist[-1]:.3f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, hist in runs.items():
            ax.plot(range(1, args.rounds + 1), hist, label=name)
        ax.set_xlabel("communication round")
        ax.set_ylabel("global test accuracy")
        ax.set_title("FedAvg: IID vs non-IID client data")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("fedavg_accuracy.png", dpi=150)
        print("\nsaved fedavg_accuracy.png")


if __name__ == "__main__":
    main()
