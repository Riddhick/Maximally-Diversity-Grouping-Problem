import argparse
import csv
import os

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from data_generation import load_instance


RAW_COLS = [
    "n", "G", "run", "alpha",
    "status", "sol_count", "obj", "bound", "gap_pct",
    "runtime", "nodes", "min_div", "max_div", "std_div",
    "min_share_ratio", "groups"
]


def solve_mdgp_iqp_propfair(
    D, G, alpha, time_limit, threads, mipgap, symbreak, seed=0
):
    """
    Solve MDGP with the proportional fair share constraint:

        div(G_g) >= (alpha / |G|) * sum_{k=1}^{G} div(G_k),   for all g,

    where div(G_g) = sum_{i<j} d[i,j] * x[i,g] * x[j,g].

    The objective is unchanged: maximize total within-group diversity.
    alpha = 0 recovers the unconstrained MDGP; alpha = 1 forces all groups
    to have exactly the same diversity.
    """
    N = D.shape[0]

    if N % G != 0:
        raise ValueError(f"N={N} must be divisible by G={G}.")
    group_size = N // G

    model = gp.Model("MDGP_IQP_PropFair")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.NonConvex = 2
    model.Params.MIPGap = mipgap
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads

    x = model.addVars(N, G, vtype=GRB.BINARY, name="x")

    # div_g = sum_{i<j} d[i,j] * x[i,g] * x[j,g]
    group_div = [
        gp.quicksum(
            D[i, j] * x[i, g] * x[j, g]
            for i in range(N - 1)
            for j in range(i + 1, N)
        )
        for g in range(G)
    ]
    total_div = gp.quicksum(group_div)

    # Objective: maximize total within-group diversity.
    model.setObjective(total_div, GRB.MAXIMIZE)

    # Each item is assigned to exactly one group.
    model.addConstrs(
        (
            gp.quicksum(x[i, g] for g in range(G)) == 1
            for i in range(N)
        ),
        name="assign_one_group",
    )

    # All groups have equal size.
    model.addConstrs(
        (
            gp.quicksum(x[i, g] for i in range(N)) == group_size
            for g in range(G)
        ),
        name="equal_group_size",
    )

    # Proportional fair share:
    #   div(G_g) >= (alpha / G) * sum_k div(G_k)   for every group g.
    share = alpha / G
    for g in range(G):
        model.addQConstr(
            group_div[g] - share * total_div >= 0,
            name=f"prop_fairshare_{g}",
        )

    if symbreak:
        # Valid: the constraints are symmetric across groups.
        model.addConstr(x[0, 0] == 1, name="symbreak")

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

        assignment = np.array(
            [[x[i, g].X for g in range(G)] for i in range(N)]
        ).argmax(axis=1)

        # D is assumed symmetric with zero diagonal, as in the original code.
        div_values = np.array([
            D[np.ix_(assignment == g, assignment == g)].sum() / 2.0
            for g in range(G)
        ])
        total = float(div_values.sum())

        res["min_div"] = float(div_values.min())
        res["max_div"] = float(div_values.max())
        res["std_div"] = float(div_values.std(ddof=0))
        # Smallest group's fraction of the total diversity. Compare with
        # alpha / G (the required lower bound on this fraction).
        res["min_share_ratio"] = (
            float(div_values.min() / total) if total > 0 else np.nan
        )
        res["groups"] = " ".join(map(str, assignment))

        # Check objective consistency and proportional fair share numerically.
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
        description="Solve the proportional-fair-share-constrained MDGP IQP."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--groups", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--time-limit", type=float, default=1800.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mipgap", type=float, default=1e-4)
    parser.add_argument("--symbreak", action="store_true")
    parser.add_argument(
        "--outdir", default="mdgp_results",
        help="Directory containing data/ and where results are written."
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        choices=[0.10, 0.25, 0.50, 0.75],
        default=[0.10, 0.25, 0.50, 0.75],
        metavar="ALPHA",
        help=(
            "One or more alpha values. For example: "
            "--alphas 0.10 0.25 0.50 0.75. Each group must receive at "
            "least (alpha / G) of the total diversity."
        ),
    )
    parser.add_argument(
        "--raw-output",
        default="raw_results_propfair_iqp.csv"
    )
    parser.add_argument(
        "--summary-output",
        default="summary_results_propfair_iqp.csv"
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

        # Run every requested alpha in one script execution.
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

                        result = solve_mdgp_iqp_propfair(
                            D=D,
                            G=G,
                            alpha=alpha,
                            time_limit=args.time_limit,
                            threads=args.threads,
                            mipgap=args.mipgap,
                            symbreak=args.symbreak,
                        )

                        row = {
                            "n": n,
                            "G": G,
                            "run": run,
                            "alpha": alpha,
                            **result,
                        }
                        writer.writerow(row)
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