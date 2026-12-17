"""Compare predictors with fixed development folds and a separate final split."""
import csv
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

OUT = Path(__file__).resolve().parent / "outputs"
SEED = 42
# Each pair represents a fictional (distance in km, delivery time in minutes).
TRIPS = np.array([
    [1, 12], [2, 15], [3, 14], [4, 19], [5, 21],
    [6, 20], [7, 25], [8, 27], [9, 31], [10, 29],
    [11, 35], [12, 36], [13, 41], [14, 40], [15, 45],
    [16, 48], [17, 53], [18, 52], [19, 56], [20, 61]
], dtype=float)


def data(name):
    if name == "Wine":
        return load_wine(return_X_y=True)
    return TRIPS[:, :1], TRIPS[:, 1]


def split(name, y):
    wine = name == "Wine"
    dev, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                random_state=SEED, stratify=y if wine else None)
    cv = (StratifiedKFold(5, shuffle=True, random_state=SEED) if wine
        else KFold(4, shuffle=True, random_state=SEED))
    folds = [(dev[a], dev[b]) for a, b in cv.split(dev, y[dev])]
    return dev, test, folds


def metric(name, actual, predicted):
    if name == "Wine":
        return f1_score(actual, predicted, average="macro")
    return mean_absolute_error(actual, predicted)


def validate(name, model, X, y, folds):
    scores, rows = [], []
    for train, valid in folds:
        fitted = clone(model).fit(X[train], y[train])
        prediction = fitted.predict(X[valid])
        scores.append(metric(name, y[valid], prediction))
        rows.append(valid.tolist())
    return np.array(scores), rows


def baselines():
    for name, model in [('Delivery', DummyRegressor()),
                        ('Wine', DummyClassifier(strategy='most_frequent'))]:
        X, y = data(name)
        dev, test, folds = split(name, y)
        scores, _ = validate(name, model, X, y, folds)
        print(name, 'development', len(dev), 'reserved', len(test))
        print(type(model).__name__, 'folds', scores, 'mean', scores.mean())


def candidates(name):
    if name == "Delivery":
        return {
            "Mean": DummyRegressor(),
            "Linear": LinearRegression(),
            "Quadratic": make_pipeline(PolynomialFeatures(2, include_bias=False),
                                    LinearRegression()),
        }
    return {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "KNN-5": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "KNN-3": make_pipeline(StandardScaler(), KNeighborsClassifier(3)),
        "RBF SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }


def select(name):
    X, y = data(name)
    dev, test, folds = split(name, y)
    models = candidates(name)
    means, records = {}, []
    for label, model in models.items():
        scores, rows = validate(name, model, X, y, folds)
        means[label] = scores.mean()
        for i, (score, ids) in enumerate(zip(scores, rows), start=1):
            records.append([name, label, i, score, " ".join(map(str, ids))])
    choose = max if name == 'Wine' else min
    winner = choose(means, key=means.get)
    return winner, means, records


def save(filename, header, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    report, validation, predictions = [], [], []
    for name in ("Delivery", "Wine"):
        X, y = data(name)
        dev, test, folds = split(name, y)
        winner, means, records = select(name)
        validation.extend(records)
        unit = "macro F1" if name == "Wine" else "MAE (minutes)"
        report.append(f"{name} | {len(dev)} development, {len(test)} held out")
        report.append(f"Mean validation {unit} over {len(folds)} folds")
        report.extend(f"  {key:12} {score:.6f}" for key, score in means.items())

        # Only the chosen model sees the held-out features for prediction.
        model = candidates(name)[winner].fit(X[dev], y[dev])
        pred = model.predict(X[test])
        score = metric(name, y[test], pred)
        report.append(f"Selected {winner} | held-out {unit} = {score:.6f}")
        for i, value in zip(test, pred):
            km = X[i, 0] if name == "Delivery" else ""
            predictions.append([name, winner, i, km, y[i], value])
        if name == "Wine":
            report.append(f"Accuracy = {accuracy_score(y[test], pred):.6f}")
            report.append(f"Incorrect row IDs = {test[pred != y[test]].tolist()}")
        else:
            j = np.argmax(abs(y[test] - pred))
            report.append(f"Largest error at {X[test[j], 0]:g} km | "
                        f"actual {y[test[j]]:g}, predicted {pred[j]:.3f} minutes")
        report.append("")
    save("validation.csv", ["dataset", "model", "fold", "score", "validation_ids"], validation)
    save("predictions.csv", ["dataset", "model", "row_id", "km", "actual", "predicted"], predictions)
    text = "\n".join(report)
    (OUT / "results.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
