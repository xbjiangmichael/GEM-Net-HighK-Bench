"""Check released prediction IDs and, with local data, recompute test metrics."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = {
    "highk_bench": (3399, 424, 424),
    "mp_petousis": (844, 105, 105),
}
SPLIT_KEYS = ("id_train", "id_val", "id_test")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_split(name):
    split = load_json(ROOT / "splits" / f"{name}.json")
    ids = [str(key) for part in SPLIT_KEYS for key in split[part]]
    if tuple(len(split[part]) for part in SPLIT_KEYS) != BENCHMARKS[name]:
        raise ValueError(f"Unexpected split size for {name}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs for {name}")
    return split


def read_predictions(path, test_ids):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "prediction"]:
            raise ValueError(f"Unexpected CSV schema in {path}")
        values = {}
        for row in reader:
            material = row["id"]
            value = float(row["prediction"])
            if material in values or not math.isfinite(value):
                raise ValueError(f"Invalid prediction for {material} in {path}")
            values[material] = value
    if values.keys() != set(test_ids):
        raise ValueError(f"Test IDs do not match the fixed split in {path}")
    return values


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    first = 0
    while first < len(order):
        end = first + 1
        while end < len(order) and values[order[end]] == values[order[first]]:
            end += 1
        rank = (first + 1 + end) / 2
        for index in order[first:end]:
            ranks[index] = rank
        first = end
    return ranks


def read_targets(path, test_ids):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix.lower() == ".csv":
            rows = list(csv.DictReader(f))
            identifier = "id"
        else:
            rows = json.load(f)
            identifier = "jid"
    wanted = set(test_ids)
    values = {}
    for row in rows:
        k = str(row[identifier])
        if k not in wanted:
            continue
        if k in values:
            raise ValueError(f"Duplicate target ID {k} in {path}")
        value = row["target"]
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"Invalid target for {k} in {path}")
        values[k] = result
    if values.keys() != wanted:
        raise ValueError(f"Targets do not cover the fixed test split: {path}")
    return values


def compute_metrics(predictions, targets):
    ids = sorted(targets)
    y = [targets[k] for k in ids]
    p = [predictions[k] for k in ids]
    if min(p) <= -1:
        raise ValueError("Log-MAE is undefined for predictions at or below -1")
    errors = [estimate - truth for truth, estimate in zip(y, p)]
    y_order = sorted(ids, key=lambda k: (-targets[k], k))
    p_order = sorted(ids, key=lambda k: (-predictions[k], k))
    metrics = {
        "mae": statistics.mean(abs(e) for e in errors),
        "rmse": math.sqrt(statistics.mean(e * e for e in errors)),
        "spearman_rho": statistics.correlation(average_ranks(y), average_ranks(p)),
        "log_mae": statistics.mean(abs(math.log1p(estimate) - math.log1p(truth)) for truth, estimate in zip(y, p)),
        "signed_bias": statistics.mean(errors),
    }
    for k in (10, 20, 50):
        metrics[f"top{k}_hits"] = len(set(y_order[:k]) & set(p_order[:k]))
    for label, low, high in (("low", 0, 10), ("mid", 10, 30), ("high", 30, math.inf)):
        region = [abs(e) for truth, e in zip(y, errors) if low <= truth < high]
        if region:
            metrics[f"{label}_mae"] = statistics.mean(region)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--highk", type=Path, help="Local HighK-Bench dataset JSON or id,target CSV")
    parser.add_argument("--petousis", type=Path, help="Local MP Petousis dataset JSON or id,target CSV")
    args = parser.parse_args()
    sources = {"highk_bench": args.highk, "mp_petousis": args.petousis}
    report = ROOT / "results" / "metrics.csv"
    with report.open(encoding="utf-8", newline="") as f:
        recorded = {(row["benchmark"], row["run"]): row for row in csv.DictReader(f)}
    runs_checked = 0
    metrics_checked = 0
    for name in BENCHMARKS:
        test = read_split(name)["id_test"]
        targets = read_targets(sources[name], test) if sources[name] else None
        for path in sorted((ROOT / "predictions" / name).glob("*.csv")):
            values = read_predictions(path, test)
            row = recorded.pop((name, path.stem))
            if int(row["n"]) != len(values):
                raise ValueError(f"Unexpected result count for {path.name}")
            runs_checked += 1
            if targets:
                computed = compute_metrics(values, targets)
                for field, actual in computed.items():
                    if not math.isclose(actual, float(row[field]), rel_tol=1e-6, abs_tol=1e-6):
                        raise ValueError(f"{name}/{path.stem}: {field} differs from the recorded result")
                metrics_checked += 1
    if recorded:
        raise ValueError("Missing prediction files: " + repr(sorted(recorded)))
    print(f"Verified test IDs for {runs_checked} prediction files and metrics for {metrics_checked}.")


if __name__ == "__main__":
    main()
