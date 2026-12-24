from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

import plots


ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "tables"
SEED = 67
IRIS_FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def save_table(name, frame, *, index=True):
    frame.to_csv(TABLES / f"{name}.csv", index=index)


def load_data(rng):
    a = rng.normal(0, 1, 1000)
    b = rng.uniform(-3, 3, 1000)
    c = np.concatenate((rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)))
    rng.shuffle(c)
    samples = pd.DataFrame({"A": a, "B": b, "C": c})

    dataset = load_iris(as_frame=True)
    iris = dataset.data.copy()
    iris.columns = IRIS_FEATURES
    iris["species"] = dataset.target.map(dict(enumerate(dataset.target_names))).astype("string")
    return samples, iris


def summarize(data):
    stats = data.describe().T.rename(columns={"25%": "q1", "50%": "median", "75%": "q3"})
    stats = stats.rename(columns={"count": "n"})
    stats["n"] = stats["n"].astype(int)
    stats["range"] = stats["max"] - stats["min"]
    stats["iqr"] = stats["q3"] - stats["q1"]
    return stats.rename_axis("feature")


def save_data_tables(samples, iris):
    save_table("synthetic_samples", samples, index=False)
    save_table("iris", iris, index=False)

    metadata = pd.DataFrame({"dtype": iris.dtypes.astype(str), "missing": iris.isna().sum()})
    metadata.index.name = "column"
    save_table("iris_columns", metadata)
    print(f"Iris: {len(iris)} строк, {len(iris.columns)} столбцов")
    print(iris.head().to_string(index=False), metadata.to_string(), sep="\n\n")

    counts = iris["species"].value_counts(sort=False).rename("n").to_frame()
    counts["share"] = counts["n"] / len(iris)
    save_table("iris_species_counts", counts)
    print("\nЧисленность видов Iris")
    print(counts.to_string())

    sample_stats = summarize(samples)
    iris_stats = summarize(iris[IRIS_FEATURES])
    save_table("descriptive_statistics", pd.concat([sample_stats, iris_stats]))
    sample_std = sample_stats["std"]
    iris_iqr = iris_stats["iqr"]
    print(f"\nНаибольшее стандартное отклонение у выборки {sample_std.idxmax()} ({sample_std.max():.4f})")
    print(f"Наибольший IQR в Iris у признака {iris_iqr.idxmax()} ({iris_iqr.max():.2f} см)")

    lengths = iris.groupby("species", sort=False)["petal_length"]
    by_species = lengths.agg(n="size", mean="mean", median="median", std="std")
    by_species["q1"] = lengths.quantile(0.25)
    by_species["q3"] = lengths.quantile(0.75)
    by_species["iqr"] = by_species["q3"] - by_species["q1"]
    save_table("petal_length_by_species", by_species)

    ordered_a = pd.Series(np.sort(samples["A"]), name="A", index=range(1, len(samples) + 1))
    ordered_a.index.name = "position"
    save_table("sample_a_sorted_ends", pd.concat([ordered_a.head(), ordered_a.tail()]))
    return counts


def strongest_pair(correlations):
    rows, columns = np.triu_indices(len(correlations), k=1)
    values = correlations.to_numpy()[rows, columns]
    best = abs(values).argmax()
    return correlations.index[rows[best]], correlations.columns[columns[best]], values[best]


def save_ecdf_threshold(petal_lengths):
    estimates = {"setosa": 1.0, "versicolor": 0.3, "virginica": 0.0}
    rows = []
    for species, values in petal_lengths.items():
        median = values.median()
        count = (values <= 4).sum()
        rows.append({"species": species, "n": len(values), "graph_estimate_at_4_cm": estimates[species],
                     "count_at_most_4_cm": count, "share_at_most_4_cm": count / len(values),
                     "median_cm": median, "share_below_median": (values < median).mean(),
                     "share_at_most_median": (values <= median).mean()})
    save_table("ecdf_threshold_4_cm", pd.DataFrame(rows).set_index("species"))


def bootstrap(values, rng):
    n = len(values)
    resamples = rng.choice(values.to_numpy(), size=(1000, n), replace=True)
    estimates = pd.DataFrame({"mean": resamples.mean(axis=1), "median": np.median(resamples, axis=1)})
    estimates.index = pd.RangeIndex(1, len(estimates) + 1, name="repeat")
    save_table("bootstrap_estimates", estimates)

    original = pd.Series({"mean": values.mean(), "median": values.median()})
    summary = summarize(estimates)
    summary.insert(0, "original", original)
    save_table("bootstrap_summary", summary)
    return estimates, original


def main():
    TABLES.mkdir(exist_ok=True)
    plots.FIGURES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    samples, iris = load_data(rng)
    counts = save_data_tables(samples, iris)
    groups = {name: part for name, part in iris.groupby("species", sort=False)}
    petal_lengths = {name: part["petal_length"] for name, part in groups.items()}

    plots.plot_sample_histograms(samples)
    plots.plot_mixture_histograms(samples["C"])
    plots.plot_species_counts(counts)
    plots.plot_petal_boxes(groups)
    plots.plot_petal_scatter(groups)
    correlations = iris[IRIS_FEATURES].corr(method="pearson")
    save_table("iris_pearson_correlations", correlations)
    group_r = pd.Series({
        name: part["petal_length"].corr(part["petal_width"]) for name, part in groups.items()
    }, name="pearson_r").rename_axis("species")
    save_table("petal_correlations_by_species", group_r)
    first, second, r = strongest_pair(correlations)
    print(f"Наибольший модуль корреляции у пары {first} и {second} (r = {r:.4f})")
    plots.plot_correlations(correlations)
    plots.plot_ecdf("07_synthetic_ecdf", dict(samples.items()), plots.SAMPLE_COLORS,
              "Эмпирические функции распределения выборок A, B и C", "Значение")
    plots.plot_ecdf("08_petal_length_ecdf", petal_lengths, plots.SPECIES_COLORS,
              "Эмпирические функции распределения длины лепестка по видам", "Длина лепестка, см", threshold=4)
    save_ecdf_threshold(petal_lengths)
    virginica = petal_lengths["virginica"]
    estimates, original = bootstrap(virginica, rng)
    plots.plot_bootstrap(estimates, original, len(virginica))
    print(f"\nРезультаты сохранены в {ROOT}")


if __name__ == "__main__":
    main()
