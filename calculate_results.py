"""Reproduce Table 2 and dataset counts from local CSVs, without loading models."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "plots" / "external_eval"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def print_counts(predictions):
    sources = Counter(row["source"] for row in predictions)
    reviewed = Counter(row["source"] for row in predictions if row["reviewed"] == "True")
    print(f"External requests: {len(predictions):,} ({reviewed.total():,} reviewed)")
    for source, count in sources.items():
        print(f"  {source}: {count:,} ({reviewed[source]:,} reviewed)")

    # These two dataset files are optional and are ignored by Git.
    train_path = ROOT / "banking77.csv"
    test_path = ROOT / "banking77_test.csv"
    if not (train_path.exists() and test_path.exists()):
        print("BANKING77 counts unavailable. Place banking77.csv and banking77_test.csv beside this script.")
        return

    train = len(read_rows(train_path))
    test = read_rows(test_path)
    # data_analysis.split_dataset uses train_test_split with a 20% validation set.
    validation = math.ceil(train * 0.2)
    labels = {row["label"] for row in predictions}
    matched = sum(row["label"] in labels for row in test)
    print(f"BANKING77 requests: {train + len(test):,}")
    print(f"  Original training set: {train:,} ({train - validation:,} training, {validation:,} validation)")
    print(f"  Test set: {len(test):,} ({matched:,} in the {len(labels)} mapped intents)")


def check_score(name, calculated, saved):
    if not math.isclose(calculated, float(saved), abs_tol=1e-10):
        raise ValueError(f"{name}: calculated {calculated:.6%}, saved {float(saved):.6%}")


def calculate(predictions, runs, show_seeds):
    # Only external predictions are saved. BANKING77 scores come from by_seed.csv.
    external_key = f"all_{len(predictions)}_accuracy"
    columns = {key for key in predictions[0] if " seed " in key}
    banking = defaultdict(list)
    external = defaultdict(list)
    for run in runs:
        model = run["model"]
        column = f"{model} seed {run['seed']}"
        if column not in columns:
            raise ValueError(f"Missing or duplicate prediction column for {column}")
        columns.remove(column)
        correct = sum(int(row[column]) == int(row["label"]) for row in predictions)
        accuracy = correct / len(predictions)
        check_score(column, accuracy, run[external_key])
        banking[model].append(float(run["banking77_full"]))
        external[model].append(accuracy)
        if show_seeds:
            print(f"{column:<28} {correct:,}/{len(predictions):,} correct  {accuracy:.2%}")
    if columns:
        raise ValueError(f"Missing runs in by_seed.csv: {sorted(columns)}")

    print(f"\n{'Model':<22} {'Seeds':>5} {'BANKING77':>11} {'External':>11}")
    summary = {row["model"]: row for row in read_rows(RESULTS / "summary.csv")}
    if summary.keys() != banking.keys():
        raise ValueError("The models in summary.csv and by_seed.csv differ")
    for model, scores in banking.items():
        bank_avg, ext_avg = mean(scores), mean(external[model])
        check_score(f"{model} BANKING77", bank_avg, summary[model]["banking77_full"])
        check_score(f"{model} external", ext_avg, summary[model][external_key])
        print(f"{model:<22} {len(scores):>5} {bank_avg:>11.2%} {ext_avg:>11.2%}")
    print("\nExternal predictions match by_seed.csv. Both means match summary.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--by-seed", action="store_true", help="Show external correct counts and accuracy per seed")
    args = parser.parse_args()
    predictions = read_rows(RESULTS / "predictions.csv")
    runs = read_rows(RESULTS / "by_seed.csv")
    if not predictions or not runs:
        parser.error("predictions.csv and by_seed.csv must both contain data")
    print_counts(predictions)
    calculate(predictions, runs, args.by_seed)


if __name__ == "__main__":
    main()
