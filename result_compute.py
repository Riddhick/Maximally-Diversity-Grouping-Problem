
import os
import re
import glob
import math
import argparse
import warnings

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_RAW_DIR = "mdgp_results"
DEFAULT_DATA_DIR = "mdgp_results/data"
DEFAULT_OUTPUT_DIR = "mdgp_results/fairness_analysis"

FORMULATIONS = ["ilp", "iqp", "pnk"]

# Original raw-result naming convention
RAW_FILES = {
    "ilp": [
        ("standard", "raw_results_ilp.csv"),
        ("fair", "raw_results_epsilon_ilp.csv"),
    ],
    "iqp": [
        ("standard", "raw_results_iqp.csv"),
        ("fair", "raw_results_epsilon_iqp.csv"),
    ],
    "pnk": [
        ("standard", "raw_results_pnk.csv"),
        ("fair", "raw_results_epsilon_pnk.csv"),
    ],
}


# ============================================================
# 1. GOWER DISTANCE
# EXACTLY REPLICATES YOUR DATA GENERATION IMPLEMENTATION
# ============================================================

def gower_matrix(X):
    """
    Gower distance for numeric attributes.

    Reproduces the original data-generation function.
    """

    rng_k = X.max(axis=0) - X.min(axis=0)

    keep = rng_k > 0

    Xn = X[:, keep] / rng_k[keep]

    D = (
        np.abs(Xn[:, None, :] - Xn[None, :, :])
        .sum(axis=2) / X.shape[1]
    )

    np.fill_diagonal(D, 0.0)

    return D


# ============================================================
# 2. LOAD ORIGINAL INSTANCE
# ============================================================

def load_distance_matrix(n, run, data_dir):
    """
    Prefer saved NPZ distance matrix.
    Otherwise reconstruct from original attribute CSV.
    """

    npz_path = os.path.join(
        data_dir,
        f"n{n:03d}_run{run:02d}.npz"
    )

    csv_path = os.path.join(
        data_dir,
        f"n{n:03d}_run{run:02d}.csv"
    )

    if os.path.exists(npz_path):

        z = np.load(npz_path)

        D = z["D"]

        return D, "npz"

    elif os.path.exists(csv_path):

        X = pd.read_csv(csv_path).to_numpy(dtype=float)

        D = gower_matrix(X)

        return D, "reconstructed_from_csv"

    else:

        raise FileNotFoundError(
            f"Instance not found: {npz_path} or {csv_path}"
        )


# ============================================================
# 3. DECODE GROUP ASSIGNMENTS
# ============================================================

def parse_groups(value, n, G):
    """
    Decode individual-to-group assignment vector.

    Example:
        '1 0 1 0 0 1'

    Returns:
        Array of length n with labels mapped to 0,...,G-1.
    """

    if pd.isna(value):
        return None

    # Remove brackets and commas if present
    s = str(value).strip()
    s = s.replace("[", " ").replace("]", " ")
    s = s.replace(",", " ")

    groups = np.fromstring(s, sep=" ", dtype=int)

    if len(groups) != n:
        raise ValueError(
            f"Assignment length {len(groups)} != n={n}"
        )

    labels = np.unique(groups)

    if len(labels) != G:
        raise ValueError(
            f"Expected {G} groups, found {len(labels)}"
        )

    # Remap labels to 0,...,G-1
    mapping = {
        label: idx
        for idx, label in enumerate(labels)
    }

    groups = np.array(
        [mapping[x] for x in groups],
        dtype=int
    )

    return groups


# ============================================================
# 4. CALCULATE DIVERSITY FOR EACH GROUP
# ============================================================

def calculate_group_diversity(D, assignment, G):
    """
    Group diversity:

        D_g = sum_{i<j, i,j in C_g} d_ij

    Returns:
        group_diversities
        group_sizes
        average_pairwise_diversities
    """

    diversity = np.zeros(G, dtype=float)

    sizes = np.zeros(G, dtype=int)

    average_pairwise = np.zeros(G, dtype=float)

    for g in range(G):

        members = np.where(assignment == g)[0]

        sizes[g] = len(members)

        if len(members) >= 2:

            sub = D[np.ix_(members, members)]

            diversity[g] = np.triu(
                sub, k=1
            ).sum()

            number_of_pairs = math.comb(
                len(members), 2
            )

            average_pairwise[g] = (
                diversity[g] / number_of_pairs
            )

    return diversity, sizes, average_pairwise


# ============================================================
# 5. FAIRNESS METRICS
# ============================================================

def calculate_gini(values):

    values = np.asarray(values, dtype=float)

    if np.any(values < 0):
        raise ValueError("Gini requires nonnegative values.")

    total = values.sum()

    if total <= 0:
        return np.nan

    x = np.sort(values)

    m = len(x)

    ranks = np.arange(1, m + 1)

    return (
        2 * np.sum(ranks * x) / (m * total)
        - (m + 1) / m
    )


def calculate_jain(values):

    values = np.asarray(values, dtype=float)

    denominator = len(values) * np.sum(values ** 2)

    if denominator <= 0:
        return np.nan

    return values.sum() ** 2 / denominator


def calculate_fairness_metrics(diversity):

    diversity = np.asarray(
        diversity, dtype=float
    )

    G = len(diversity)

    total = diversity.sum()

    mean = diversity.mean()

    std = diversity.std(ddof=0)

    sorted_values = np.sort(diversity)

    # Number of groups included in bottom 25%
    k = max(1, math.ceil(0.25 * G))

    bottom_k = sorted_values[:k]

    # Number of groups included in bottom 50%
    k50 = max(1, math.ceil(0.50 * G))

    bottom_50 = sorted_values[:k50]

    return {

        "total_group_diversity": total,

        "mean_group_diversity": mean,

        "min_group_diversity": diversity.min(),

        "max_group_diversity": diversity.max(),

        "range_group_diversity": (
            diversity.max() - diversity.min()
        ),

        "std_group_diversity": std,

        "cv_group_diversity": (
            std / mean if mean > 0 else np.nan
        ),

        "gini_diversity": calculate_gini(diversity),

        "jain_fairness_index": calculate_jain(diversity),

        "bottom_25_mean_diversity": bottom_k.mean(),

        "bottom_50_mean_diversity": bottom_50.mean(),

        "median_group_diversity": np.median(diversity),

        "top_25_mean_diversity": (
            sorted_values[-k:].mean()
        ),

    }


# ============================================================
# 6. VALIDATION AGAINST ORIGINAL RAW RESULTS
# ============================================================

def validation_metrics(row, diversity, metrics):

    checks = {}

    comparisons = {

        "min_div": metrics["min_group_diversity"],

        "max_div": metrics["max_group_diversity"],

        "std_div": metrics["std_group_diversity"],

        "obj": metrics["total_group_diversity"],

    }

    for original_col, reconstructed in comparisons.items():

        original = row.get(original_col, np.nan)

        if pd.notna(original):

            error = abs(float(original) - reconstructed)

            checks[f"{original_col}_abs_error"] = error

            checks[f"{original_col}_match"] = (
                error <= 1e-5
            )

        else:

            checks[f"{original_col}_abs_error"] = np.nan

            checks[f"{original_col}_match"] = np.nan

    return checks


# ============================================================
# 7. PROCESS ONE RAW FILE
# ============================================================

def process_raw_file(
    filepath,
    formulation,
    method,
    data_dir
):

    print(f"\nProcessing: {filepath}")

    df = pd.read_csv(filepath)

    required = {
        "n", "G", "run", "sol_count", "groups"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {filepath}: {missing}"
        )

    wide_rows = []

    long_rows = []

    metric_rows = []

    validation_rows = []

    for _, row in df.iterrows():

        n = int(row["n"])

        G = int(row["G"])

        run = int(row["run"])

        sol_count = int(row["sol_count"])

        epsilon_fraction = row.get(
            "epsilon_fraction", np.nan
        )

        base = {

            "formulation": formulation,

            "method": method,

            "n": n,

            "G": G,

            "run": run,

            "epsilon_fraction": epsilon_fraction,

            "epsilon": row.get("epsilon", np.nan),

            "status": row.get("status", np.nan),

            "sol_count": sol_count,

            "obj": row.get("obj", np.nan),

            "bound": row.get("bound", np.nan),

            "gap_pct": row.get("gap_pct", np.nan),

            "runtime": row.get("runtime", np.nan),

            "nodes": row.get("nodes", np.nan),

            "source_file": os.path.basename(filepath),

        }

        # No incumbent solution: retain the run,
        # but group-level diversity is unavailable.

        if sol_count <= 0 or pd.isna(row["groups"]):

            base["reconstruction_status"] = (
                "no_feasible_incumbent"
            )

            wide_rows.append(base)

            metric_rows.append(base.copy())

            continue

        try:

            assignment = parse_groups(
                row["groups"], n, G
            )

            D, distance_source = load_distance_matrix(
                n, run, data_dir
            )

            if D.shape != (n, n):

                raise ValueError(
                    f"Distance matrix shape {D.shape} "
                    f"does not match n={n}"
                )

            diversity, sizes, average_pairwise = (
                calculate_group_diversity(
                    D, assignment, G
                )
            )

            metrics = calculate_fairness_metrics(
                diversity
            )

            # Verify equal group sizes
            equal_size = len(np.unique(sizes)) == 1

            # Wide output
            wide = base.copy()

            wide["distance_source"] = distance_source

            wide["reconstruction_status"] = "success"

            wide["equal_group_sizes"] = equal_size

            for g in range(G):

                wide[f"D_{g+1}"] = diversity[g]

                wide[f"group_size_{g+1}"] = sizes[g]

                wide[f"mean_pairwise_D_{g+1}"] = (
                    average_pairwise[g]
                )

            wide_rows.append(wide)

            # Long output: one row per group
            for g in range(G):

                long_rows.append({

                    **base,

                    "group_id": g,

                    "group_size": sizes[g],

                    "group_diversity": diversity[g],

                    "mean_pairwise_diversity": (
                        average_pairwise[g]
                    ),

                })

            # Fairness metrics output
            metric_record = {

                **base,

                **metrics,

                "distance_source": distance_source,

                "equal_group_sizes": equal_size,

                "reconstruction_status": "success",

            }

            metric_rows.append(metric_record)

            # Validation
            checks = validation_metrics(
                row, diversity, metrics
            )

            validation_rows.append({

                **base,

                **checks,

                "distance_source": distance_source,

                "equal_group_sizes": equal_size,

            })

        except Exception as e:

            warnings.warn(
                f"Failed: {formulation}, {method}, "
                f"n={n}, G={G}, run={run}: {e}"
            )

            base["reconstruction_status"] = (
                f"error: {str(e)}"
            )

            wide_rows.append(base)

            metric_rows.append(base.copy())

    return (
        wide_rows,
        long_rows,
        metric_rows,
        validation_rows
    )


# ============================================================
# 8. SUMMARY BY CONFIGURATION
# ============================================================

def create_summary(metrics_df):

    if metrics_df.empty:
        return pd.DataFrame()

    valid = metrics_df[
        metrics_df["reconstruction_status"] == "success"
    ].copy()

    if valid.empty:
        return pd.DataFrame()

    metrics_to_summarize = [

        "total_group_diversity",

        "min_group_diversity",

        "max_group_diversity",

        "range_group_diversity",

        "std_group_diversity",

        "cv_group_diversity",

        "gini_diversity",

        "jain_fairness_index",

        "bottom_25_mean_diversity",

        "bottom_50_mean_diversity",

        "runtime",

        "gap_pct",

    ]

    grouping = [

        "formulation",

        "method",

        "n",

        "G",

        "epsilon_fraction",

    ]

    available = [
        c for c in metrics_to_summarize
        if c in valid.columns
    ]

    summary = (
        valid.groupby(grouping, dropna=False)[available]
        .agg(["mean", "median", "std", "min", "max", "count"])
        .reset_index()
    )

    # Flatten multi-level column names
    summary.columns = [
        "_".join(str(x) for x in col if x != "")
        if isinstance(col, tuple)
        else col
        for col in summary.columns
    ]

    return summary


# ============================================================
# 9. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir",
        default=DEFAULT_RAW_DIR
    )

    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    all_wide = []

    all_long = []

    all_metrics = []

    all_validation = []

    # Process all six formulations/method combinations
    for formulation, files in RAW_FILES.items():

        for method, filename in files:

            filepath = os.path.join(
                args.raw_dir, filename
            )

            if not os.path.exists(filepath):

                warnings.warn(
                    f"File not found, skipping: {filepath}"
                )

                continue

            results = process_raw_file(
                filepath,
                formulation,
                method,
                args.data_dir
            )

            wide, long, metrics, validation = results

            all_wide.extend(wide)

            all_long.extend(long)

            all_metrics.extend(metrics)

            all_validation.extend(validation)

    # Convert to DataFrames
    wide_df = pd.DataFrame(all_wide)

    long_df = pd.DataFrame(all_long)

    metrics_df = pd.DataFrame(all_metrics)

    validation_df = pd.DataFrame(all_validation)

    # Save outputs
    outputs = {

        "group_diversity_all_runs.csv": wide_df,

        "group_diversity_long.csv": long_df,

        "fairness_metrics_all_runs.csv": metrics_df,

        "reconstruction_validation.csv": validation_df,

    }

    for filename, frame in outputs.items():

        path = os.path.join(
            args.output_dir, filename
        )

        frame.to_csv(path, index=False)

        print(f"Saved: {path}")

    # Summary
    summary = create_summary(metrics_df)

    summary_path = os.path.join(
        args.output_dir,
        "summary_by_configuration.csv"
    )

    summary.to_csv(summary_path, index=False)

    print(f"Saved: {summary_path}")

    # Validation report
    if not validation_df.empty:

        check_cols = [
            "min_div_match",
            "max_div_match",
            "std_div_match",
            "obj_match",
        ]

        print("\n========== VALIDATION ==========")

        for col in check_cols:

            if col in validation_df.columns:

                print(
                    col,
                    validation_df[col].value_counts(
                        dropna=False
                    ).to_dict()
                )

    print("\n========== COMPLETED ==========")

    print(
        f"Total raw runs processed: {len(wide_df)}"
    )

    print(
        f"Successful group reconstructions: "
        f"{len(long_df)} group records"
    )

    print(
        f"Output directory: {args.output_dir}"
    )


if __name__ == "__main__":
    main()


