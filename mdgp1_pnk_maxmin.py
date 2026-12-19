import argparse
import csv
import os
from itertools import combinations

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

RAW_FILE = "raw_results_maxmin_pnk.csv"
SUMMARY_FILE = "summary_results_maxmin_pnk.csv"


# ----------------------------------------------------------------------------
# Shared model pieces: constraints (23)-(26) and (28)-(34)
# ----------------------------------------------------------------------------
def _base_model(N, G, name, time_limit, threads, mipgap, seed):
    """
    xbar_ij (i<j) binary; xbar_ii = 1 and xbar_ij = xbar_ji are enforced by substitution
    (X(a,b) returns the constant 1 for a == b and the single variable xb[min,max] otherwise).

    w_ipq = xbar_ip * xbar_iq  (i, p, q all in the same group), linearised by (31)-(34).
    For i == p (resp. i == q) the constraints reduce to w_ipq = xbar_iq (resp. xbar_ip), because
    xbar_ii = 1, so no separate variable is needed there: W(i,p,q) returns that variable directly.
    This is exactly (28)-(34), with the trivial cases eliminated.
    """
    group_size = N // G
    model = gp.Model(name)
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mipgap
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads

    pairs = [(i, j) for i in range(N - 1) for j in range(i + 1, N)]
    xb = model.addVars(pairs, vtype=GRB.BINARY, name="xbar")

    def X(a, b):
        if a == b:
            return 1.0
        return xb[a, b] if a < b else xb[b, a]

    # Triangle (transitivity) constraints (23)-(25)
    for i, j, k in combinations(range(N), 3):
        model.addConstr(xb[i, j] + xb[j, k] - xb[i, k] <= 1)
        model.addConstr(xb[i, j] + xb[i, k] - xb[j, k] <= 1)
        model.addConstr(xb[i, k] + xb[j, k] - xb[i, j] <= 1)

    # Degree constraints (26): every item has exactly N/G - 1 group mates
    for i in range(N):
        model.addConstr(
            gp.quicksum(X(i, j) for j in range(N) if j != i) == group_size - 1,
            name=f"degree_{i}",
        )

    # w_ipq linearisation (31)-(34), only where i is distinct from p and q
    w = {}
    for i in range(N):
        for p, q in pairs:
            if i == p or i == q:
                continue
            wv = model.addVar(lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name=f"w_{i}_{p}_{q}")
            w[i, p, q] = wv
            model.addConstr(wv <= X(i, p))
            model.addConstr(wv <= X(i, q))
            model.addConstr(wv >= X(i, p) + X(i, q) - 1)

    def W(i, p, q):
        if i == p:
            return X(i, q)
        if i == q:
            return X(i, p)
        return w[i, p, q]

    return model, xb, w, W, pairs


def _item_div(D, W, pairs, i):
    """Linear expression: diversity of the group containing item i, sum_{p<q} d_pq w_ipq."""
    return gp.quicksum(D[p, q] * W(i, p, q) for (p, q) in pairs)


def _recover(xb, pairs, N, G):
    """Group labels from the equivalence relation xbar (incumbent)."""
    group_size = N // G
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
    return assign


def _group_divs(D, assign, G):
    return np.array([D[np.ix_(assign == k, assign == k)].sum() / 2.0 for k in range(G)])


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
# Stage 1:  max D_min   s.t.  sum_{p<q} d_pq w_ipq >= D_min  for all items i
# ----------------------------------------------------------------------------
def solve_stage1(D, G, time_limit, threads, mipgap, seed=0):
    N = D.shape[0]
    m, xb, w, W, pairs = _base_model(N, G, "MDGP_maxmin_PnK_stage1", time_limit, threads, mipgap, seed)

    # D_min >= 0. If all d_ij >= 0, the smallest group cannot exceed the average group,
    # which is at most (total pairwise diversity) / G -> valid upper bound.
    ub = np.triu(D, 1).sum() / G if D.min() >= 0 else GRB.INFINITY
    dmin = m.addVar(lb=0.0, ub=ub, vtype=GRB.CONTINUOUS, name="Dmin")

    m.setObjective(dmin, GRB.MAXIMIZE)
    for i in range(N):
        m.addConstr(_item_div(D, W, pairs, i) >= dmin, name=f"fair_{i}")

    m.optimize()

    res = _stats(m)
    res.update(dmin=np.nan, assign=None, div=None)
    if m.SolCount > 0:
        assign = _recover(xb, pairs, N, G)
        div = _group_divs(D, assign, G)
        res["assign"], res["div"] = assign, div
        # Realised min group diversity of the incumbent (>= D_min.X up to tolerance); carried to
        # stage 2 so that the incumbent stays feasible there.
        res["dmin"] = div.min()
    m.dispose()
    return res


# ----------------------------------------------------------------------------
# Stage 2:  max sum_{i<j} d_ij xbar_ij  s.t.  sum_{p<q} d_pq w_ipq >= D_min*  for all i
# ----------------------------------------------------------------------------
def solve_stage2(D, G, dmin_star, start_assign, time_limit, threads, mipgap, seed=0):
    N = D.shape[0]
    m, xb, w, W, pairs = _base_model(N, G, "MDGP_maxmin_PnK_stage2", time_limit, threads, mipgap, seed)

    m.setObjective(gp.quicksum(D[i, j] * xb[i, j] for (i, j) in pairs), GRB.MAXIMIZE)
    for i in range(N):
        m.addConstr(_item_div(D, W, pairs, i) >= dmin_star, name=f"fair_{i}")

    # Warm start from the stage-1 solution (xbar and the induced w)
    if start_assign is not None:
        a = np.asarray(start_assign)
        for (i, j) in pairs:
            xb[i, j].Start = 1.0 if a[i] == a[j] else 0.0
        for (i, p, q), wv in w.items():
            wv.Start = 1.0 if (a[i] == a[p] and a[i] == a[q]) else 0.0

    m.optimize()

    res = _stats(m)
    res.update(obj=np.nan, assign=None, div=None)
    if m.SolCount > 0:
        res["obj"] = m.ObjVal
        assign = _recover(xb, pairs, N, G)
        div = _group_divs(D, assign, G)
        res["assign"], res["div"] = assign, div
        assert abs(div.sum() - m.ObjVal) < 1e-5 * max(1.0, abs(m.ObjVal)), "objective mismatch"
    m.dispose()
    return res


# ----------------------------------------------------------------------------
# Two-stage driver
# ----------------------------------------------------------------------------
def solve_mdgp_maxmin_pnk(D, G, time_limit, time_limit2, threads, mipgap, seed=0):
    res = {c: np.nan for c in RAW_COLS if c not in ("n", "G", "run")}
    res["groups"] = ""

    s1 = solve_stage1(D, G, time_limit, threads, mipgap, seed)
    for k in ("status", "sol_count", "dmin", "bound", "gap_pct", "runtime", "nodes"):
        res[f"s1_{k}"] = s1[k]
    res["total_runtime"] = s1["runtime"]

    if s1["assign"] is None:          # no incumbent in stage 1 -> nothing to feed stage 2
        return res

    final_assign, final_div = s1["assign"], s1["div"]

    s2 = solve_stage2(D, G, s1["dmin"], s1["assign"], time_limit2, threads, mipgap, seed)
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
    raw = pd.read_csv(os.path.join(outdir, RAW_FILE))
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
    out.to_csv(os.path.join(outdir, SUMMARY_FILE), index=False)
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
                    res = solve_mdgp_maxmin_pnk(D, G, a.time_limit, tl2, a.threads, a.mipgap)
                    w.writerow({"n": n, "G": G, "run": r, **res})
                    f.flush()
                    print(f"n={n:3d} G={G:2d} run={r:2d} "
                          f"S1[status={res['s1_status']} Dmin={res['s1_dmin']:.4f} t={res['s1_runtime']:.1f}s] "
                          f"S2[status={res['s2_status']} obj={res['s2_obj']:.4f} t={res['s2_runtime']:.1f}s]",
                          flush=True)
    summarize(a.outdir)


if __name__ == "__main__":
    main()