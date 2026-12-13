import argparse
import csv
import os
from itertools import combinations

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from data_generation import load_instance


RAW_COLS = [
    "n", "G", "run", "alpha",
    "status", "sol_count", "obj", "bound", "gap_pct",
    "runtime", "nodes", "min_div", "max_div", "std_div",
    "min_share_ratio", "groups",
]


def solve_mdgp_pnk_propfair(
    D, G, alpha, time_limit, threads, mipgap, seed=0
):
    """
    Papenberg & Klau pairwise formulation of MDGP with the proportional
    fair share constraint.

    xbar[i,j] = 1 iff items i and j belong to the same group.
    The diagonal is defined implicitly as xbar[i,i] = 1, and symmetry is
    handled by the X(i,j) accessor.

    For each item i:
        item_div[i] = sum_{p<q} D[p,q] * w[i,p,q]
    where w[i,p,q] = xbar[i,p] * xbar[i,q], i.e. item_div[i] is the
    diversity of the group containing item i.

    Proportional fair share:
        item_div[i] >= (alpha / G) * sum_{p<q} D[p,q] * xbar[p,q],
        for every item i.

    The right-hand side sum is the total within-group diversity (the
    objective). Since every group contains at least one item, imposing the
    constraint for every item is equivalent to imposing it for every group.
    """
    N = D.shape[0]
    if N % G != 0:
        raise ValueError(f"N={N} must be divisible by G={G}.")

    group_size = N // G
    model = gp.Model("MDGP_PNK_PropFair")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mipgap
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads

    pairs = list(combinations(range(N), 2))
    triples = list(combinations(range(N), 3))

    # Binary pairwise same-group variables, defined for i < j.
    xb = model.addVars(pairs, vtype=GRB.BINARY, name="xbar")

    def X(i, j):
        """Return xbar[i,j], using xbar[i,i] = 1 and symmetry."""
        if i == j:
            return 1.0
        return xb[i, j] if i < j else xb[j, i]

    # Total within-group diversity (objective).
    total_div = gp.quicksum(D[i, j] * xb[i, j] for i, j in pairs)
    model.setObjective(total_div, GRB.MAXIMIZE)

    # Triangle/transitivity constraints, three for every i < j < k.
    for i, j, k in triples:
        model.addConstr(
            xb[i, j] + xb[j, k] - xb[i, k] <= 1,
            name=f"triangle_1_{i}_{j}_{k}",
        )
        model.addConstr(
            xb[i, j] + xb[i, k] - xb[j, k] <= 1,
            name=f"triangle_2_{i}_{j}_{k}",
        )
        model.addConstr(
            xb[i, k] + xb[j, k] - xb[i, j] <= 1,
            name=f"triangle_3_{i}_{j}_{k}",
        )

    # Equal group size: each item has exactly group_size - 1 group-mates.
    model.addConstrs(
        (
            gp.quicksum(X(i, j) for j in range(N) if j != i)
            == group_size - 1
            for i in range(N)
        ),
        name="equal_group_size",
    )

    # w[i,p,q] = xbar[i,p] * xbar[i,q], for every i and p < q.
    # Continuous w is sufficient because xbar is binary and the three
    # linking inequalities enforce the exact product.
    w = model.addVars(
        range(N), pairs, lb=0.0, ub=1.0,
        vtype=GRB.CONTINUOUS, name="w",
    )

    model.addConstrs(
        (
            w[i, p, q] <= X(i, p)
            for i in range(N) for p, q in pairs
        ),
        name="w_le_xip",
    )
    model.addConstrs(
        (
            w[i, p, q] <= X(i, q)
            for i in range(N) for p, q in pairs
        ),
        name="w_le_xiq",
    )
    model.addConstrs(
        (
            w[i, p, q] >= X(i, p) + X(i, q) - 1
            for i in range(N) for p, q in pairs
        ),
        name="w_ge_product",
    )

    # Diversity of the group containing item i.
    item_div = [
        gp.quicksum(D[p, q] * w[i, p, q] for p, q in pairs)
        for i in range(N)
    ]

    # Proportional fair share for every item i:
    #   item_div[i] >= (alpha / G) * total diversity.
    share = alpha / G
    for i in range(N):
        model.addConstr(
            item_div[i] >= share * total_div,
            name=f"prop_fairshare_{i}",
        )

    model.optimize()

    res = {
        "status": model.Status,
        "sol_count": model.SolCount,
        "runtime": model.Runtime,
        "nodes": model.NodeCount,
        "obj": np.nan,
        "bound": np.nan,
        "gap_pct": np.nan,
        "min_div": np.nan,
        "max_div": np.nan,
        "std_div": np.nan,
        "min_share_ratio": np.nan,
        "groups": "",
    }

    try:
        res["bound"] = model.ObjBound
    except gp.GurobiError:
        pass

    if model.SolCount > 0:
        res["obj"] = model.ObjVal
        res["gap_pct"] = 100.0 * model.MIPGap

        # Recover group labels from the pairwise equivalence relation.
        same = np.eye(N, dtype=bool)
        for i, j in pairs:
            if xb[i, j].X > 0.5:
                same[i, j] = same[j, i] = True

        assignment = -np.ones(N, dtype=int)
        group_id = 0
        for i in range(N):
            if assignment[i] < 0:
                members = np.flatnonzero(same[i])
                assignment[members] = group_id
                group_id += 1

        if group_id != G:
            raise RuntimeError(
                f"Expected {G} groups, recovered {group_id}."
            )
        if not all((assignment == g).sum() == group_size for g in range(G)):
            raise RuntimeError("Recovered groups do not have equal sizes.")

        div_values = np.array([
            D[np.ix_(assignment == g, assignment == g)].sum() / 2.0
            for g in range(G)
        ])
        total = float(div_values.sum())

        res["min_div"] = float(div_values.min())
        res["max_div"] = float(div_values.max())
        res["std_div"] = float(div_values.std(ddof=0))
        # Smallest group's fraction of total diversity; compare with alpha/G.
        res["min_share_ratio"] = (
            float(div_values.min() / total) if total > 0 else np.nan
        )
        res["groups"] = " ".join(map(str, assignment))

        assert abs(total - model.ObjVal) < (
            1e-5 * max(1.0, abs(model.ObjVal))
        ), "Objective mismatch between extracted groups and Gurobi objective."

        required = share * total
        if div_values.min() < required - 1e-5 * max(1.0, abs(required)):
            raise RuntimeError(
                "Returned solution violates proportional fair share: "
                f"min_div={div_values.min()}, required={required}"
            )

    model.dispose()
    return res


def summarize_propfair(outdir, raw_filename, summary_filename):
    raw_path = os.path.join(outdir, raw_filename)
    if not os.path.exists(raw_path):
        print(f"No result file to summarize: {raw_path}")
        return None

    raw = pd.read_csv(raw_path)
    rows = []

    for (n, G, alpha), df in raw.groupby(["n", "G", "alpha"], dropna=False):
        feasible = df[df["sol_count"] > 0]
        optimal = feasible[feasible["status"] == GRB.OPTIMAL]
        not_optimal = feasible[feasible["status"] != GRB.OPTIMAL]
        infeasible = df[df["status"] == GRB.INFEASIBLE]

        rows.append({
            "n": n,
            "G": G,
            "alpha": alpha,
            "alpha_over_G": alpha / G,
            "runs": len(df),
            "n_feasible": len(feasible),
            "n_optimal": len(optimal),
            "n_feasible_not_optimal": len(not_optimal),
            "n_infeasible": len(infeasible),
            "avg_obj": feasible["obj"].mean(),
            "avg_time_s": df["runtime"].mean(),
            "avg_gap_pct_feasible_not_optimal": (
                not_optimal["gap_pct"].mean() if len(not_optimal) else np.nan
            ),
            "avg_min_group_div": feasible["min_div"].mean(),
            "avg_max_group_div": feasible["max_div"].mean(),
            "avg_std_group_div": feasible["std_div"].mean(),
            "avg_min_share_ratio": feasible["min_share_ratio"].mean(),
        })

    result = pd.DataFrame(rows).sort_values(["alpha", "n", "G"])
    result.to_csv(os.path.join(outdir, summary_filename), index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(result.round(6).to_string(index=False))

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Solve the proportional-fair-share-constrained PNK MDGP."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--groups", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--time-limit", type=float, default=1800.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mipgap", type=float, default=1e-4)
    parser.add_argument(
        "--outdir", default="mdgp_results",
        help="Directory containing data/ and where results are written.",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        choices=[0.10, 0.25, 0.50, 0.75],
        default=[0.10, 0.25, 0.50, 0.75],
        metavar="ALPHA",
        help=(
            "One or more alpha values, e.g. --alphas 0.10 0.25 0.50 0.75. "
            "Each group must receive at least (alpha / G) of the total "
            "diversity."
        ),
    )
    parser.add_argument(
        "--raw-output", default="raw_results_propfair_pnk.csv"
    )
    parser.add_argument(
        "--summary-output", default="summary_results_propfair_pnk.csv"
    )
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.summarize_only:
        summarize_propfair(args.outdir, args.raw_output, args.summary_output)
        return

    for n in args.sizes:
        for G in args.groups:
            if n % G:
                raise SystemExit(
                    f"n={n} is not divisible by G={G}; equal group sizes "
                    "require n % G == 0."
                )

    # Remove duplicate alphas while preserving the order supplied on the CLI.
    alphas = list(dict.fromkeys(args.alphas))

    raw_path = os.path.join(args.outdir, args.raw_output)
    done = set()

    if os.path.exists(raw_path):
        previous = pd.read_csv(raw_path)
        done = {
            (int(row.n), int(row.G), int(row.run), float(row.alpha))
            for row in previous.itertuples(index=False)
        }

    new_file = not os.path.exists(raw_path)

    print("\nAlpha values selected:", alphas)

    with open(raw_path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RAW_COLS)
        if new_file:
            writer.writeheader()

        for alpha in alphas:
            print(f"\n{'=' * 72}")
            print(f"Starting alpha = {alpha:.2f}")
            print(f"{'=' * 72}")

            for n in args.sizes:
                for G in args.groups:
                    print(
                        f"\nRunning n={n}, G={G}, alpha={alpha:.2f}: "
                        f"each group must have div >= {alpha / G:.4f} "
                        f"* total diversity"
                    )

                    for run in range(1, args.runs + 1):
                        run_key = (n, G, run, float(alpha))
                        if run_key in done:
                            print(
                                f"Skipping completed n={n}, G={G}, run={run}, "
                                f"alpha={alpha:.2f}",
                                flush=True,
                            )
                            continue

                        _, D = load_instance(n, run, args.outdir)
                        result = solve_mdgp_pnk_propfair(
                            D=D,
                            G=G,
                            alpha=alpha,
                            time_limit=args.time_limit,
                            threads=args.threads,
                            mipgap=args.mipgap,
                        )

                        writer.writerow({
                            "n": n,
                            "G": G,
                            "run": run,
                            "alpha": alpha,
                            **result,
                        })
                        file.flush()
                        done.add(run_key)

                        print(
                            f"n={n:3d} G={G:2d} run={run:2d} "
                            f"alpha={alpha:.2f} "
                            f"status={result['status']} "
                            f"sol_count={result['sol_count']} "
                            f"obj={result['obj']:.6f} "
                            f"gap={result['gap_pct']:.3f}% "
                            f"time={result['runtime']:.1f}s",
                            flush=True,
                        )

    summarize_propfair(args.outdir, args.raw_output, args.summary_output)


if __name__ == "__main__":
    main()