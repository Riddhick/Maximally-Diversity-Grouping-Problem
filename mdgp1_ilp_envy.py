import argparse
import csv
import os

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from data_generation import load_instance


RAW_COLS = [
    "n", "G", "run", "epsilon_fraction", "delta", "epsilon",
    "status", "sol_count", "obj", "bound", "gap_pct",
    "runtime", "nodes", "min_div", "max_div", "std_div", "groups",
]


def solve_mdgp_ilp_epsilon(
    D, G, epsilon, time_limit, threads, mipgap, symbreak, seed=0
):
    """
    Solve the linearized MDGP ILP with epsilon-envy-freeness.

    For each group g:
        div_g = sum_{i<j} D[i,j] * z[i,j,g]

    Epsilon-envy-freeness is enforced by:
        |div_m - div_n| <= epsilon, for every pair m < n.

    The z variables and their linking constraints are the same as in
    the original ILP formulation.
    """
    N = D.shape[0]
    if N % G != 0:
        raise ValueError(f"N={N} must be divisible by G={G}.")

    model = gp.Model("MDGP_ILP_Epsilon")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mipgap
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads

    pairs = [(i, j) for i in range(N - 1) for j in range(i + 1, N)]

    x = model.addVars(N, G, vtype=GRB.BINARY, name="x")
    z = model.addVars(
        pairs, G, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="z"
    )

    # Diversity contribution of each group.
    group_div = [
        gp.quicksum(D[i, j] * z[i, j, g] for (i, j) in pairs)
        for g in range(G)
    ]

    # Objective: maximize total within-group diversity.
    model.setObjective(gp.quicksum(group_div), GRB.MAXIMIZE)

    # Each item is assigned to exactly one group.
    model.addConstrs(
        (gp.quicksum(x[i, g] for g in range(G)) == 1 for i in range(N)),
        name="assign_one_group",
    )

    # All groups have equal size.
    group_size = N // G
    model.addConstrs(
        (gp.quicksum(x[i, g] for i in range(N)) == group_size
         for g in range(G)),
        name="equal_group_size",
    )

    # Link z[i,j,g] to the assignment variables:
    # z[i,j,g] = 1 iff both i and j are assigned to group g.
    model.addConstrs(
        (z[i, j, g] <= x[i, g] for (i, j) in pairs for g in range(G)),
        name="z_le_xi",
    )
    model.addConstrs(
        (z[i, j, g] <= x[j, g] for (i, j) in pairs for g in range(G)),
        name="z_le_xj",
    )
    model.addConstrs(
        (z[i, j, g] >= x[i, g] + x[j, g] - 1
         for (i, j) in pairs for g in range(G)),
        name="z_ge_xi_xj",
    )

    # Epsilon-envy-freeness:
    # |div(G_m) - div(G_n)| <= epsilon, for all ordered pairs m != n.
    #
    # The absolute-value constraint is equivalent to imposing
    # div(G_m) - div(G_n) <= epsilon for every m != n.
    # Using all ordered pairs enforces both directions.
    for m in range(G):
        for n in range(G):
            if m != n:
                model.addConstr(
                    group_div[m] - group_div[n] <= epsilon,
                    name=f"epsilon_envy_{m}_{n}",
                )

    if symbreak:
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

        # Recalculate group diversity from the returned assignment.
        div_values = np.array([
            D[np.ix_(assignment == g, assignment == g)].sum() / 2.0
            for g in range(G)
        ])

        res["min_div"] = float(div_values.min())
        res["max_div"] = float(div_values.max())
        res["std_div"] = float(div_values.std(ddof=0))
        res["groups"] = " ".join(map(str, assignment))

        assert abs(div_values.sum() - model.ObjVal) < (
            1e-5 * max(1.0, abs(model.ObjVal))
        ), "Objective mismatch between extracted groups and Gurobi objective."

        observed_disparity = float(div_values.max() - div_values.min())
        if observed_disparity > epsilon + 1e-5 * max(1.0, abs(epsilon)):
            raise RuntimeError(
                "Returned solution violates epsilon disparity: "
                f"observed={observed_disparity}, epsilon={epsilon}"
            )

    model.dispose()
    return res


def summarize_epsilon(outdir, raw_filename, summary_filename):
    raw_path = os.path.join(outdir, raw_filename)
    if not os.path.exists(raw_path):
        print(f"No result file to summarize: {raw_path}")
        return None

    raw = pd.read_csv(raw_path)
    rows = []

    group_cols = ["n", "G", "epsilon_fraction", "delta", "epsilon"]
    for (n, G, epsilon_fraction, delta, epsilon), df in raw.groupby(
        group_cols, dropna=False
    ):
        feasible = df[df["sol_count"] > 0]
        optimal = feasible[feasible["status"] == GRB.OPTIMAL]
        not_optimal = feasible[feasible["status"] != GRB.OPTIMAL]

        rows.append({
            "n": n,
            "G": G,
            "epsilon_fraction": epsilon_fraction,
            "delta": delta,
            "epsilon": epsilon,
            "runs": len(df),
            "n_feasible": len(feasible),
            "n_optimal": len(optimal),
            "n_feasible_not_optimal": len(not_optimal),
            "avg_obj": feasible["obj"].mean(),
            "avg_time_s": df["runtime"].mean(),
            "avg_gap_pct_feasible_not_optimal": (
                not_optimal["gap_pct"].mean() if len(not_optimal) else np.nan
            ),
            "avg_min_group_div": feasible["min_div"].mean(),
            "avg_max_group_div": feasible["max_div"].mean(),
            "avg_std_group_div": feasible["std_div"].mean(),
            "avg_observed_disparity": (
                feasible["max_div"] - feasible["min_div"]
            ).mean(),
        })

    result = pd.DataFrame(rows).sort_values(
        ["epsilon_fraction", "n", "G"]
    )
    result.to_csv(os.path.join(outdir, summary_filename), index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(result.round(6).to_string(index=False))

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Solve the epsilon-envy-freeness-constrained MDGP ILP."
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
        help="Directory containing data/ and the original summary CSV.",
    )
    parser.add_argument(
        "--baseline-summary",
        default="summary_results_ilp.csv",
        help="Original unconstrained ILP summary used to calculate delta.",
    )
    parser.add_argument(
        "--epsilon-fractions",
        type=float,
        nargs="+",
        choices=[0.10, 0.25, 0.50, 0.75],
        default=[0.25],
        metavar="FRACTION",
        help=(
            "One or more epsilon fractions, e.g. "
            "--epsilon-fractions 0.10 0.25 0.50 0.75. "
            "Each epsilon is fraction * delta."
        ),
    )
    parser.add_argument(
        "--raw-output", default="raw_results_epsilon_ilp.csv"
    )
    parser.add_argument(
        "--summary-output", default="summary_results_epsilon_ilp.csv"
    )
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.summarize_only:
        summarize_epsilon(args.outdir, args.raw_output, args.summary_output)
        return

    for n in args.sizes:
        for G in args.groups:
            if n % G:
                raise SystemExit(
                    f"n={n} is not divisible by G={G}; equal group sizes "
                    "require n % G == 0."
                )

    baseline_path = os.path.join(args.outdir, args.baseline_summary)
    if not os.path.exists(baseline_path):
        raise FileNotFoundError(
            f"Baseline summary not found: {baseline_path}\\n"
            "Run the original ILP code first to generate "
            "summary_results_ilp.csv."
        )

    baseline = pd.read_csv(baseline_path)
    required = {"n", "G", "avg_min_group_div", "avg_max_group_div"}
    missing = required.difference(baseline.columns)
    if missing:
        raise ValueError(
            f"{baseline_path} is missing required columns: {sorted(missing)}"
        )

    baseline["delta"] = (
        baseline["avg_max_group_div"] - baseline["avg_min_group_div"]
    ).clip(lower=0)

    epsilon_fractions = list(dict.fromkeys(args.epsilon_fractions))
    raw_path = os.path.join(args.outdir, args.raw_output)
    done = set()

    if os.path.exists(raw_path):
        previous = pd.read_csv(raw_path)
        done = {
            (int(row.n), int(row.G), int(row.run), float(row.epsilon_fraction))
            for row in previous.itertuples(index=False)
        }

    new_file = not os.path.exists(raw_path)

    print("\\nEpsilon-fraction values selected:", epsilon_fractions)
    print("\\nDelta values calculated from the original ILP summary:")
    print(baseline[["n", "G", "delta"]].round(6).to_string(index=False))

    with open(raw_path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RAW_COLS)
        if new_file:
            writer.writeheader()

        for epsilon_fraction in epsilon_fractions:
            baseline["epsilon"] = epsilon_fraction * baseline["delta"]
            epsilon_map = {
                (int(row["n"]), int(row["G"])): (
                    float(row["delta"]), float(row["epsilon"])
                )
                for _, row in baseline.iterrows()
            }

            print(f"\\n{'=' * 72}")
            print(f"Starting epsilon_fraction = {epsilon_fraction:.2f}")
            print(f"{'=' * 72}")
            print(
                baseline[["n", "G", "delta", "epsilon"]]
                .round(6).to_string(index=False)
            )

            for n in args.sizes:
                for G in args.groups:
                    key = (n, G)
                    if key not in epsilon_map:
                        raise KeyError(
                            f"No baseline summary row for n={n}, G={G} "
                            f"in {baseline_path}."
                        )

                    delta, epsilon = epsilon_map[key]
                    print(
                        f"\\nRunning n={n}, G={G}, "
                        f"epsilon_fraction={epsilon_fraction:.2f}: "
                        f"delta={delta:.6f}, epsilon={epsilon:.6f}"
                    )

                    for run in range(1, args.runs + 1):
                        run_key = (n, G, run, float(epsilon_fraction))
                        if run_key in done:
                            print(
                                f"Skipping completed n={n}, G={G}, run={run}, "
                                f"epsilon_fraction={epsilon_fraction:.2f}",
                                flush=True,
                            )
                            continue

                        _, D = load_instance(n, run, args.outdir)
                        result = solve_mdgp_ilp_epsilon(
                            D=D,
                            G=G,
                            epsilon=epsilon,
                            time_limit=args.time_limit,
                            threads=args.threads,
                            mipgap=args.mipgap,
                            symbreak=args.symbreak,
                        )

                        writer.writerow({
                            "n": n,
                            "G": G,
                            "run": run,
                            "epsilon_fraction": epsilon_fraction,
                            "delta": delta,
                            "epsilon": epsilon,
                            **result,
                        })
                        file.flush()
                        done.add(run_key)

                        print(
                            f"n={n:3d} G={G:2d} run={run:2d} "
                            f"epsilon_fraction={epsilon_fraction:.2f} "
                            f"status={result['status']} "
                            f"sol_count={result['sol_count']} "
                            f"obj={result['obj']:.6f} "
                            f"gap={result['gap_pct']:.3f}% "
                            f"time={result['runtime']:.1f}s",
                            flush=True,
                        )

    summarize_epsilon(args.outdir, args.raw_output, args.summary_output)


if __name__ == "__main__":
    main()