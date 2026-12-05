import argparse
import csv
import os
from itertools import combinations

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from data_generation import load_instance

RAW_COLS = ["n", "G", "run", "status", "sol_count", "obj", "bound", "gap_pct",
            "runtime", "nodes", "min_div", "max_div", "std_div", "groups"]

RAW_FILE = "raw_results_pnk.csv"
SUMMARY_FILE = "summary_results_pnk.csv"


def solve_mdgp_pnk(D, G, time_limit, threads, mipgap, seed=0):
    """
    Pairwise (equivalence-relation) formulation of MDGP:
        xbar_ij = 1 iff i and j are in the same group (i < j)

        max   sum_{i<j} d_ij xbar_ij
        s.t.  xbar_ij + xbar_jk - xbar_ik <= 1     (triangle / transitivity)
              xbar_ij + xbar_ik - xbar_jk <= 1     for all i<j<k
              xbar_ik + xbar_jk - xbar_ij <= 1
              sum_{j != i} xbar_ij = N/G - 1       for all i  (equal group size)
              xbar_ij in {0,1}
    """
    N = D.shape[0]
    group_size = N // G
    model = gp.Model("MDGP_pnk")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mipgap
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads

    pairs = [(i, j) for i in range(N - 1) for j in range(i + 1, N)]
    xb = model.addVars(pairs, vtype=GRB.BINARY, name="xbar")

    def X(a, b):
        """xbar with ordered indices."""
        return xb[a, b] if a < b else xb[b, a]

    # Objective: sum_{i<j} d_ij * xbar_ij
    model.setObjective(gp.quicksum(D[i, j] * xb[i, j] for (i, j) in pairs), GRB.MAXIMIZE)

    # Triangle (transitivity) constraints, three per triple i<j<k
    for i, j, k in combinations(range(N), 3):
        model.addConstr(xb[i, j] + xb[j, k] - xb[i, k] <= 1)
        model.addConstr(xb[i, j] + xb[i, k] - xb[j, k] <= 1)
        model.addConstr(xb[i, k] + xb[j, k] - xb[i, j] <= 1)

    # Degree constraints: every item has exactly N/G - 1 group mates
    # sum_{j>i} xbar_ij + sum_{j<i} xbar_ji = N/G - 1
    for i in range(N):
        model.addConstr(
            gp.quicksum(X(i, j) for j in range(N) if j != i) == group_size - 1,
            name=f"degree_{i}",
        )

    model.optimize()

    m = model
    res = dict(status=m.Status, sol_count=m.SolCount, runtime=m.Runtime,
               nodes=m.NodeCount, obj=np.nan, bound=np.nan, gap_pct=np.nan,
               min_div=np.nan, max_div=np.nan, std_div=np.nan, groups="")
    try:
        res["bound"] = m.ObjBound
    except gp.GurobiError:
        pass
    if m.SolCount > 0:
        res["obj"] = m.ObjVal
        res["gap_pct"] = 100.0 * m.MIPGap

        # Recover group labels from the equivalence relation
        same = np.zeros((N, N), dtype=bool)
        for (i, j) in pairs:
            if xb[i, j].X > 0.5:
                same[i, j] = same[j, i] = True
        assign = -np.ones(N, dtype=int)
        g = 0
        for i in range(N):
            if assign[i] < 0:
                assign[i] = g
                assign[same[i]] = g
                g += 1
        assert g == G, f"expected {G} groups, recovered {g}"
        assert all((assign == k).sum() == group_size for k in range(G)), "unequal group sizes"

        div = np.array([D[np.ix_(assign == k, assign == k)].sum() / 2.0 for k in range(G)])
        res["min_div"], res["max_div"] = div.min(), div.max()
        res["std_div"] = div.std(ddof=0)
        res["groups"] = " ".join(map(str, assign))
        assert abs(div.sum() - m.ObjVal) < 1e-5 * max(1.0, abs(m.ObjVal)), "objective mismatch"
    m.dispose()
    return res


def summarize(outdir):
    raw = pd.read_csv(os.path.join(outdir, RAW_FILE))
    rows = []
    for (n, G), df in raw.groupby(["n", "G"]):
        feas = df[df["sol_count"] > 0]
        opt = df[df["status"] == GRB.OPTIMAL]
        not_opt = feas[feas["status"] != GRB.OPTIMAL]
        rows.append({
            "n": n, "G": G, "runs": len(df),
            "avg_obj": feas["obj"].mean(),
            "avg_time_s": df["runtime"].mean(),
            "avg_gap_pct (feasible, not optimal)": not_opt["gap_pct"].mean() if len(not_opt) else np.nan,
            "n_not_opt_with_sol": len(not_opt),
            "n_feasible": len(feas),
            "n_optimal": len(opt),
            "avg_min_group_div": feas["min_div"].mean(),
            "avg_max_group_div": feas["max_div"].mean(),
            "avg_std_group_div": feas["std_div"].mean(),
        })
    out = pd.DataFrame(rows).sort_values(["n", "G"])
    out.to_csv(os.path.join(outdir, SUMMARY_FILE), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.round(4).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    ap.add_argument("--groups", type=int, nargs="+", default=[2, 5, 10])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--time-limit", type=float, default=1800.0, help="seconds per solve")
    ap.add_argument("--threads", type=int, default=0, help="0 = Gurobi default")
    ap.add_argument("--mipgap", type=float, default=1e-4)
    ap.add_argument("--outdir", default="mdgp_results", help="folder containing data/")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    if a.summarize_only:
        summarize(a.outdir)
        return

    for n in a.sizes:
        for G in a.groups:
            if n % G:
                raise SystemExit(f"n={n} not divisible by G={G}: MDGP needs equal group sizes")

    raw_path = os.path.join(a.outdir, RAW_FILE)
    done = set()
    if os.path.exists(raw_path):
        prev = pd.read_csv(raw_path)
        done = set(zip(prev["n"], prev["G"], prev["run"]))
    new_file = not os.path.exists(raw_path)

    with open(raw_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW_COLS)
        if new_file:
            w.writeheader()
        for n in a.sizes:
            for G in a.groups:
                for r in range(1, a.runs + 1):
                    if (n, G, r) in done:
                        continue
                    _, D = load_instance(n, r, a.outdir)
                    res = solve_mdgp_pnk(D, G, a.time_limit, a.threads, a.mipgap)
                    w.writerow({"n": n, "G": G, "run": r, **res})
                    f.flush()
                    print(f"n={n:3d} G={G:2d} run={r:2d} status={res['status']} "
                          f"obj={res['obj']:.4f} gap={res['gap_pct']:.2f}% t={res['runtime']:.1f}s",
                          flush=True)
    summarize(a.outdir)


if __name__ == "__main__":
    main()