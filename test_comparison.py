"""Check saved evidence without using held-out scores to change model choices."""
import csv
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, mean_absolute_error, accuracy_score
from compare import OUT, data, split, candidates, save

checks = []


def check(inputs, expected, actual):
    passed = actual == expected
    checks.append([f"T{len(checks)+1:02}", inputs, expected, actual, "PASS" if passed else "FAIL"])


def read_rows(filename, name):
    with (OUT / filename).open(encoding="utf-8") as file:
        return [r for r in csv.DictReader(file) if r["dataset"] == name]


report = (OUT / "results.txt").read_text(encoding="utf-8").split("\n\n")
for section, name in enumerate(("Delivery", "Wine")):
    X, y = data(name)
    dev, test, folds = split(name, y)
    expected_sizes = (16, 4) if name == "Delivery" else (142, 36)
    check(name + " split", expected_sizes, (len(dev), len(test)))
    check(name + " disjoint complete split", True,
          sorted([*dev, *test]) == list(range(len(y))))
    check(name + " training and validation isolated", True,
          all(sorted([*a, *b]) == sorted(dev) for a, b in folds))
    rows = read_rows("validation.csv", name)
    means = {}
    for label in candidates(name):
        run = [r for r in rows if r["model"] == label]
        ids = [list(map(int, r["validation_ids"].split())) for r in run]
        check(f"{name} {label} matches shared folds", True,
            ids == [b.tolist() for _, b in folds])
        means[label] = np.mean([float(r["score"]) for r in run])
    choose = max if name == "Wine" else min
    winner = choose(means, key=means.get)
    final = read_rows("predictions.csv", name)
    check(name + " only validation winner", [winner], sorted({r["model"] for r in final}))
    check(name + " held-out IDs", test.tolist(), [int(r["row_id"]) for r in final])
    pred = np.array([float(r["predicted"]) for r in final])
    check(name + " prediction shape", (expected_sizes[1],), pred.shape)
    check(name + " actual values match source", True,
        np.array_equal(y[test], [float(r["actual"]) for r in final]))
    if name == "Wine":
        check("Wine labels in {0,1,2}", True, bool(np.isin(pred, [0, 1, 2]).all()))
        score = f1_score(y[test], pred, average="macro")
        acc = accuracy_score(y[test], pred)
        check("Wine reported accuracy", f"{acc:.6f}", report[section].split("Accuracy = ")[1].splitlines()[0])
    else:
        check("Finite delivery estimates", True, bool(np.isfinite(pred).all()))
        score = mean_absolute_error(y[test], pred)
    line = next(s for s in report[section].splitlines() if s.startswith("Selected "))
    check(name + " metric from true labels", f"{score:.6f}", line.split(" = ")[1])

    model = candidates(name)[winner].fit(X[dev], y[dev])
    check(name + " one input", (1,), model.predict(X[dev[:1]]).shape)
    for label, invalid in [("empty", X[:0]), ("missing batch axis", X[dev[0]])]:
        try:
            model.predict(invalid)
            result = "accepted"
        except ValueError:
            result = "ValueError"
        check(name + " " + label, "ValueError", result)

line = LinearRegression().fit([[1], [2], [3], [4]], [7, 9, 11, 13])
error = max(abs(line.predict([[5], [6]]) - [15, 17]))
checks.append([f"T{len(checks)+1:02}", "Straight line at 5 and 6",
            "15 and 17 within 1e-9", f"max error {error}", "PASS" if error <= 1e-9 else "FAIL"])
save("test_report.csv", ["case_id", "input", "expected", "actual", "result"], checks)
failed = [row for row in checks if row[-1] == "FAIL"]
print(f"{len(checks)-len(failed)}/{len(checks)} checks passed")
if failed:
    raise SystemExit(str(failed))
