import argparse
import os

import numpy as np
import pandas as pd

N_ATTRS = 10
BASE_SEED = 2026


def gower_matrix(X: np.ndarray) -> np.ndarray:
    """Gower distance for numeric attributes (range-normalised mean abs. diff)."""
    rng_k = X.max(axis=0) - X.min(axis=0)
    keep = rng_k > 0
    Xn = X[:, keep] / rng_k[keep]
    D = np.abs(Xn[:, None, :] - Xn[None, :, :]).sum(axis=2) / X.shape[1]
    np.fill_diagonal(D, 0.0)
    return D


def instance_path(outdir, n, run, ext="npz"):
    return os.path.join(outdir, "data", f"n{n:03d}_run{run:02d}.{ext}")


def load_instance(n, run, outdir="mdgp_results"):
    """Load a saved instance -> (X, D)."""
    path = instance_path(outdir, n, run)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run mdgp_data.py first")
    z = np.load(path)
    return z["X"], z["D"]


def generate_instance(outdir, n, run, base_seed=BASE_SEED):
    """Create the dataset for (n, run) and save it (skips if it already exists)."""
    path = instance_path(outdir, n, run)
    if os.path.exists(path):
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, n, run]))
    X = rng.uniform(0.0, 1.0, size=(n, N_ATTRS))
    D = gower_matrix(X)
    np.savez_compressed(path, X=X, D=D, n=n, run=run, base_seed=base_seed)
    np.savetxt(instance_path(outdir, n, run, "csv"), X, delimiter=",",
               header=",".join(f"a{k+1}" for k in range(N_ATTRS)), comments="")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 30, 40, 50, 60, 70, 80])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=BASE_SEED)
    ap.add_argument("--outdir", default="mdgp_results")
    a = ap.parse_args()

    os.makedirs(os.path.join(a.outdir, "data"), exist_ok=True)
    created = 0
    for n in a.sizes:
        for r in range(1, a.runs + 1):
            created += generate_instance(a.outdir, n, r, a.seed)
    # merge into the existing manifest instead of overwriting it
    mpath = os.path.join(a.outdir, "data", "mdgp_data.csv")
    rows = [(n, r, os.path.basename(instance_path(a.outdir, n, r)))
            for n in a.sizes for r in range(1, a.runs + 1)]
    new_df = pd.DataFrame(rows, columns=["n", "run", "file"])
    if os.path.exists(mpath):
        new_df = pd.concat([pd.read_csv(mpath), new_df])
    new_df = (new_df.drop_duplicates(subset=["n", "run"])
                    .sort_values(["n", "run"]))
    new_df.to_csv(mpath, index=False)
    print(f"{created} new instances created, {len(rows) - created} already existed "
          f"-> {os.path.join(a.outdir, 'data')}")


if __name__ == "__main__":
    main()