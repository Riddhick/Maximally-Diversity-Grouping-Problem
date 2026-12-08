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
    "n", "G", "run", "epsilon_fraction", "delta", "epsilon",
    "status", "sol_count", "obj", "bound", "gap_pct",
    "runtime", "nodes", "min_div", "max_div", "std_div", "groups",
]


def solve_mdgp_pnk_epsilon(
    D, G, epsilon, time_limit, threads, mipgap, seed=0
):
    """
    Papenberg & Klau pairwise formulation of MDGP with epsilon-envy-freeness.

    xbar[i,j] = 1 iff items i and j belong to the same group.
    The diagonal is defined implicitly as xbar[i,i] = 1, and symmetry is
    handled by the X(i,j) accessor.

    For each item i:
        item_div[i] = sum_{p<q} D[p,q] * w[i,p,q]
    where w[i,p,q] = xbar[i,p] * xbar[i,q].

    Epsilon-envy-freeness:
        |item_div[i] - item_div[j]| <= epsilon for every i < j.

    Since items in the same group have the same item_div value, comparing
    all item pairs also bounds the diversity difference between every
    pair of groups.
    """
    N = D.shape[0]
    if N % G != 0:
        raise ValueError(f"N={N} must be divisible by G={G}.")

    group_size = N // G
    model = gp.Model("MDGP_PNK_Epsilon")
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

    # Objective: maximize total within-group diversity.
    model.setObjective(
        gp.quicksum(D[i, j] * xb[i, j] for i, j in pairs),
        GRB.MAXIMIZE,
    )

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

    # Epsilon-envy-freeness for every pair of distinct items i < j:
    # |item_div[i] - item_div[j]| <= epsilon.
    for i, j in pairs:
        model.addConstr(
            item_div[i] - item_div[j] <= epsilon,
            name=f"epsilon_envy_upper_{i}_{j}",
        )
        model.addConstr(
            item_div[j] - item_div[i] <= epsilon,
            name=f"epsilon_envy_lower_{i}_{j}",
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
        description="Solve the epsilon-envy-freeness-constrained PNK MDGP."
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--groups", type=int, nargs="+", default=[2, 5, 10])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--time-limit", type=float, default=1800.0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mipgap", type=float, default=1e-4)
    parser.add_argument(
        "--outdir", default="mdgp_results",
        help="Directory containing data/ and the original PNK summary CSV.",
    )
    parser.add_argument(
        "--baseline-summary",
        default="summary_results_pnk.csv",
        help="Original unconstrained PNK summary used to calculate delta.",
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
        "--raw-output", default="raw_results_epsilon_pnk.csv"
    )
    parser.add_argument(
        "--summary-output", default="summary_results_epsilon_pnk.csv"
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
            "Run the original PNK code first to generate "
            "summary_results_pnk.csv."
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
    print("\\nDelta values calculated from the original PNK summary:")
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
                        result = solve_mdgp_pnk_epsilon(
                            D=D,
                            G=G,
                            epsilon=epsilon,
                            time_limit=args.time_limit,
                            threads=args.threads,
                            mipgap=args.mipgap,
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