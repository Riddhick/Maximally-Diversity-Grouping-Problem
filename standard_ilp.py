import argparse
import csv
import os

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from data_generation import load_instance

RAW_COLS = ["n", "G", "run", "status", "sol_count", "obj", "bound", "gap_pct",
            "runtime", "nodes", "min_div", "max_div", "std_div", "groups"]


def solve_mdgp_ilp(D, G, time_limit, threads, mipgap, symbreak, seed=0):
    N = D.shape[0]
    d = D
    model = gp.Model("MDGP1_ILP")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mipgap
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads

    pairs = [(i, j) for i in range(N - 1) for j in range(i + 1, N)]

    x = model.addVars(N, G, vtype=GRB.BINARY, name="x")
    # z_ijg = 1 iff i and j are both in group g; 0 <= z <= 1
    z = model.addVars(pairs, G, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="z")

    # Objective: sum_g sum_{i<j} d_ij * z_ijg
    model.setObjective(
        gp.quicksum(d[i, j] * z[i, j, g] for (i, j) in pairs for g in range(G)),
        GRB.MAXIMIZE,
    )

    # Constraint (2): each item i is assigned to exactly one group
    model.addConstrs(
        (gp.quicksum(x[i, g] for g in range(G)) == 1 for i in range(N)),
        name="assign_one_group",
    )

    # Constraint (3): equal group sizes
    group_size = N // G
    model.addConstrs(
        (gp.quicksum(x[i, g] for i in range(N)) == group_size for g in range(G)),
        name="equal_group_size",
    )
    # Constraint (4): x binary -- enforced by vtype=GRB.BINARY

    # Linking constraints between z and x
    model.addConstrs((z[i, j, g] <= x[i, g] for (i, j) in pairs for g in range(G)),
                     name="z_le_xi")
    model.addConstrs((z[i, j, g] <= x[j, g] for (i, j) in pairs for g in range(G)),
                     name="z_le_xj")
    model.addConstrs((z[i, j, g] >= x[i, g] + x[j, g] - 1 for (i, j) in pairs for g in range(G)),
                     name="z_ge_xi_xj")

    if symbreak:                      # optional: groups are interchangeable
        model.addConstr(x[0, 0] == 1, name="symbreak")

    model.optimize()

    m, n = model, N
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
        assign = np.array([[x[i, g].X for g in range(G)] for i in range(n)]).argmax(axis=1)
        div = np.array([D[np.ix_(assign == g, assign == g)].sum() / 2.0 for g in range(G)])
        res["min_div"], res["max_div"] = div.min(), div.max()
        res["std_div"] = div.std(ddof=0)
        res["groups"] = " ".join(map(str, assign))
        assert abs(div.sum() - m.ObjVal) < 1e-5 * max(1.0, abs(m.ObjVal)), "objective mismatch"
    m.dispose()
    return res


def summarize(outdir):
    raw = pd.read_csv(os.path.join(outdir, "raw_results_ilp.csv"))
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
    out.to_csv(os.path.join(outdir, "summary_results_ilp.csv"), index=False)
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
    ap.add_argument("--symbreak", action="store_true", help="fix element 0 in group 0")
    ap.add_argument("--outdir", default="mdgp_results", help="folder containing data/")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    if a.summarize_only:
        summarize(a.outdir)
        return

    for n in a.sizes:
        for G in a.groups:
            if n % G:
                raise SystemExit(f"n={n} not divisible by G={G}: MDGP-1 needs equal group sizes")

    raw_path = os.path.join(a.outdir, "raw_results_ilp.csv")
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
                    res = solve_mdgp_ilp(D, G, a.time_limit, a.threads, a.mipgap, a.symbreak)
                    w.writerow({"n": n, "G": G, "run": r, **res})
                    f.flush()
                    print(f"n={n:3d} G={G:2d} run={r:2d} status={res['status']} "
                          f"obj={res['obj']:.4f} gap={res['gap_pct']:.2f}% t={res['runtime']:.1f}s",
                          flush=True)
    summarize(a.outdir)


if __name__ == "__main__":
    main()