import argparse
import csv
import os

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from data_generation import load_instance

RAW_COLS = ["n", "G", "run",
            # Stage 1: max D_min
            "s1_status", "s1_sol_count", "s1_dmin", "s1_bound", "s1_gap_pct", "s1_runtime", "s1_nodes",
            # Stage 2: max total diversity s.t. every group >= D_min*
            "s2_status", "s2_sol_count", "s2_obj", "s2_bound", "s2_gap_pct", "s2_runtime", "s2_nodes",
            # Final solution (stage 2 if available, otherwise stage 1 incumbent)
            "total_obj", "min_div", "max_div", "std_div", "total_runtime", "groups"]


# ----------------------------------------------------------------------------
# Shared model pieces: constraints (2)-(4) and (12)-(15)
# ----------------------------------------------------------------------------
def _base_model(N, G, name, time_limit, threads, mipgap, seed, symbreak):
    model = gp.Model(name)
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

    # Linking constraints (12)-(15)
    model.addConstrs((z[i, j, g] <= x[i, g] for (i, j) in pairs for g in range(G)), name="z_le_xi")
    model.addConstrs((z[i, j, g] <= x[j, g] for (i, j) in pairs for g in range(G)), name="z_le_xj")
    model.addConstrs((z[i, j, g] >= x[i, g] + x[j, g] - 1 for (i, j) in pairs for g in range(G)),
                     name="z_ge_xi_xj")

    if symbreak:                      # groups are interchangeable (constraints are symmetric in g)
        model.addConstr(x[0, 0] == 1, name="symbreak")
    return model, x, z, pairs


def _group_div(D, z, pairs, g):
    """Linear expression: within-group diversity of group g, sum_{i<j} d_ij z_ijg."""
    return gp.quicksum(D[i, j] * z[i, j, g] for (i, j) in pairs)


def _extract(m, x, D, N, G):
    """Assignment vector and per-group diversities of the incumbent (recomputed from x)."""
    assign = np.array([[x[i, g].X for g in range(G)] for i in range(N)]).argmax(axis=1)
    div = np.array([D[np.ix_(assign == g, assign == g)].sum() / 2.0 for g in range(G)])
    return assign, div


def _stats(m):
    out = dict(status=m.Status, sol_count=m.SolCount, runtime=m.Runtime,
               nodes=m.NodeCount, bound=np.nan, gap_pct=np.nan)
    try:
        out["bound"] = m.ObjBound
    except gp.GurobiError:
        pass
    if m.SolCount > 0:
        out["gap_pct"] = 100.0 * m.MIPGap
    return out


# ----------------------------------------------------------------------------
# Stage 1:  max D_min   s.t.  sum_{i<j} d_ij z_ijg >= D_min  for all g,  (2)-(4), (12)-(15)
# ----------------------------------------------------------------------------
def solve_stage1(D, G, time_limit, threads, mipgap, symbreak, seed=0):
    N = D.shape[0]
    m, x, z, pairs = _base_model(N, G, "MDGP_maxmin_ILP_stage1", time_limit, threads, mipgap,
                                 seed, symbreak)

    # D_min >= 0. If all d_ij >= 0, the smallest group cannot exceed the average group,
    # which is at most (total pairwise diversity) / G -> valid upper bound.
    ub = np.triu(D, 1).sum() / G if D.min() >= 0 else GRB.INFINITY
    dmin = m.addVar(lb=0.0, ub=ub, vtype=GRB.CONTINUOUS, name="Dmin")

    m.setObjective(dmin, GRB.MAXIMIZE)
    m.addConstrs((_group_div(D, z, pairs, g) >= dmin for g in range(G)), name="fair")

    m.optimize()

    res = _stats(m)
    res.update(dmin=np.nan, assign=None, div=None)
    if m.SolCount > 0:
        assign, div = _extract(m, x, D, N, G)
        res["assign"], res["div"] = assign, div
        # Realised min group diversity of the incumbent (>= D_min.X up to tolerance); this is
        # the value carried to stage 2 so that the incumbent stays feasible there.
        res["dmin"] = div.min()
    m.dispose()
    return res


# ----------------------------------------------------------------------------
# Stage 2:  max total diversity  s.t.  sum_{i<j} d_ij z_ijg >= D_min*  for all g
# ----------------------------------------------------------------------------
def solve_stage2(D, G, dmin_star, start_assign, time_limit, threads, mipgap, symbreak, seed=0):
    N = D.shape[0]
    m, x, z, pairs = _base_model(N, G, "MDGP_maxmin_ILP_stage2", time_limit, threads, mipgap,
                                 seed, symbreak)

    divs = [_group_div(D, z, pairs, g) for g in range(G)]
    m.setObjective(gp.quicksum(divs), GRB.MAXIMIZE)
    m.addConstrs((divs[g] >= dmin_star for g in range(G)), name="fair")

    # Warm start from the stage-1 solution (x and the induced z). With symbreak, relabel groups
    # so that item 0 is in group 0 (swap labels a[0] <-> 0).
    if start_assign is not None:
        a = np.array(start_assign)
        if symbreak:
            a = np.where(a == a[0], 0, np.where(a == 0, a[0], a))
        for i in range(N):
            for g in range(G):
                x[i, g].Start = 1.0 if a[i] == g else 0.0
        for (i, j) in pairs:
            for g in range(G):
                z[i, j, g].Start = 1.0 if (a[i] == g and a[j] == g) else 0.0

    m.optimize()

    res = _stats(m)
    res.update(obj=np.nan, assign=None, div=None)
    if m.SolCount > 0:
        res["obj"] = m.ObjVal
        assign, div = _extract(m, x, D, N, G)
        res["assign"], res["div"] = assign, div
        assert abs(div.sum() - m.ObjVal) < 1e-5 * max(1.0, abs(m.ObjVal)), "objective mismatch"
    m.dispose()
    return res


# ----------------------------------------------------------------------------
# Two-stage driver
# ----------------------------------------------------------------------------
def solve_mdgp_maxmin_ilp(D, G, time_limit, time_limit2, threads, mipgap, symbreak, seed=0):
    res = {c: np.nan for c in RAW_COLS if c not in ("n", "G", "run")}
    res["groups"] = ""

    s1 = solve_stage1(D, G, time_limit, threads, mipgap, symbreak, seed)
    for k in ("status", "sol_count", "dmin", "bound", "gap_pct", "runtime", "nodes"):
        res[f"s1_{k}"] = s1[k]
    res["total_runtime"] = s1["runtime"]

    if s1["assign"] is None:          # no incumbent in stage 1 -> nothing to feed stage 2
        return res

    final_assign, final_div = s1["assign"], s1["div"]

    s2 = solve_stage2(D, G, s1["dmin"], s1["assign"], time_limit2, threads, mipgap, symbreak, seed)
    for k in ("status", "sol_count", "obj", "bound", "gap_pct", "runtime", "nodes"):
        res[f"s2_{k}"] = s2[k]
    res["total_runtime"] += s2["runtime"]

    if s2["assign"] is not None:
        final_assign, final_div = s2["assign"], s2["div"]

    res["total_obj"] = final_div.sum()
    res["min_div"], res["max_div"] = final_div.min(), final_div.max()
    res["std_div"] = final_div.std(ddof=0)
    res["groups"] = " ".join(map(str, final_assign))
    return res


def summarize(outdir):
    raw = pd.read_csv(os.path.join(outdir, "raw_results_maxmin_ilp.csv"))
    rows = []
    for (n, G), df in raw.groupby(["n", "G"]):
        feas1 = df[df["s1_sol_count"] > 0]
        feas2 = df[df["s2_sol_count"] > 0]
        opt1 = df[df["s1_status"] == GRB.OPTIMAL]
        opt2 = df[df["s2_status"] == GRB.OPTIMAL]
        rows.append({
            "n": n, "G": G, "runs": len(df),
            "avg_Dmin*": feas1["s1_dmin"].mean(),
            "avg_total_obj": feas2["total_obj"].mean(),
            "avg_time_s1": df["s1_runtime"].mean(),
            "avg_time_s2": df["s2_runtime"].mean(),
            "avg_total_time_s": df["total_runtime"].mean(),
            "avg_gap_s1_pct": feas1["s1_gap_pct"].mean(),
            "avg_gap_s2_pct": feas2["s2_gap_pct"].mean(),
            "n_feasible_s1": len(feas1), "n_optimal_s1": len(opt1),
            "n_feasible_s2": len(feas2), "n_optimal_s2": len(opt2),
            "avg_min_group_div": feas2["min_div"].mean(),
            "avg_max_group_div": feas2["max_div"].mean(),
            "avg_std_group_div": feas2["std_div"].mean(),
        })
    out = pd.DataFrame(rows).sort_values(["n", "G"])
    out.to_csv(os.path.join(outdir, "summary_results_maxmin_ilp.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.round(4).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    ap.add_argument("--groups", type=int, nargs="+", default=[2, 5, 10])
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--time-limit", type=float, default=1200.0, help="seconds for stage 1")
    ap.add_argument("--time-limit2", type=float, default=600.0,
                    help="seconds for stage 2 (default: same as --time-limit)")
    ap.add_argument("--threads", type=int, default=0, help="0 = Gurobi default")
    ap.add_argument("--mipgap", type=float, default=1e-4)
    ap.add_argument("--symbreak", action="store_true", help="fix element 0 in group 0")
    ap.add_argument("--outdir", default="mdgp_results", help="folder containing data/")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    if a.summarize_only:
        summarize(a.outdir)
        return
    tl2 = a.time_limit if a.time_limit2 is None else a.time_limit2

    for n in a.sizes:
        for G in a.groups:
            if n % G:
                raise SystemExit(f"n={n} not divisible by G={G}: MDGP-1 needs equal group sizes")

    raw_path = os.path.join(a.outdir, "raw_results_maxmin_ilp.csv")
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
                    res = solve_mdgp_maxmin_ilp(D, G, a.time_limit, tl2, a.threads, a.mipgap, a.symbreak)
                    w.writerow({"n": n, "G": G, "run": r, **res})
                    f.flush()
                    print(f"n={n:3d} G={G:2d} run={r:2d} "
                          f"S1[status={res['s1_status']} Dmin={res['s1_dmin']:.4f} t={res['s1_runtime']:.1f}s] "
                          f"S2[status={res['s2_status']} obj={res['s2_obj']:.4f} t={res['s2_runtime']:.1f}s]",
                          flush=True)
    summarize(a.outdir)


if __name__ == "__main__":
    main()