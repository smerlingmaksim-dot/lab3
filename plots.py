from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go


FIGURES = Path(__file__).resolve().parent / "figures"
SAMPLE_COLORS = {"A": "#2474a6", "B": "#bc5b22", "C": "#207e71"}
SPECIES_COLORS = dict(zip(["setosa", "versicolor", "virginica"], SAMPLE_COLORS.values()))


def save_png(name, figure):
    figure.savefig(FIGURES / f"{name}.png", dpi=160)
    plt.close(figure)


def save_html(name, figure):
    figure.write_html(FIGURES / f"{name}.html", full_html=True, include_plotlyjs=True)


def plot_sample_histograms(samples):
    lower, upper = samples.to_numpy().min(), samples.to_numpy().max()
    edges = np.linspace(lower, upper, 21)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Распределения A, B и C на общей сетке из 20 интервалов")
    for ax, (name, values) in zip(axes, samples.items()):
        ax.hist(values, bins=edges, color=SAMPLE_COLORS[name], edgecolor="white")
        ax.axvline(values.mean(), color="black", label="Среднее")
        ax.axvline(values.median(), color="#c1305a", ls="--", label="Медиана")
        ax.set(title=f"Выборка {name}", xlabel="Значение")
    axes[0].set_ylabel("Число наблюдений")
    axes[0].legend()
    save_png("01_sample_histograms", fig)


def plot_mixture_histograms(c):
    lower, upper = c.min(), c.max()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, layout="constrained")
    fig.suptitle("Выборка C при разном числе интервалов")
    for ax, bins in zip(axes, (5, 15, 40)):
        ax.hist(c, bins=np.linspace(lower, upper, bins + 1), color=SAMPLE_COLORS["C"], edgecolor="white")
        ax.set(title=f"Интервалов {bins}", xlabel="Значение", ylabel="Число наблюдений")
    save_png("02_mixture_bins", fig)


def plot_species_counts(counts):
    labels = [f"{n} ({share:.1%})" for n, share in counts.itertuples(index=False, name=None)]
    colors = [SPECIES_COLORS[species] for species in counts.index]
    title = "Число растений каждого вида Iris"
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    bars = ax.bar(counts.index, counts["n"], color=colors)
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(title=title, xlabel="Вид", ylabel="Число растений", ylim=(0, 1.2 * counts["n"].max()))
    save_png("03_species_counts", fig)

    interactive = go.Figure(go.Bar(
        x=counts.index.tolist(), y=counts["n"].tolist(), marker_color=colors,
        text=labels, textposition="outside", cliponaxis=False,
    ))
    interactive.update_layout(title=title, xaxis_title="Вид", yaxis_title="Число растений")
    interactive.update_yaxes(range=[0, 1.2 * counts["n"].max()])
    save_html("03_species_counts", interactive)


def plot_petal_boxes(groups):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    boxes = ax.boxplot([part["petal_length"] for part in groups.values()], whis=1.5, patch_artist=True)
    for box, species in zip(boxes["boxes"], groups):
        box.set_facecolor(SPECIES_COLORS[species])
        box.set_alpha(0.55)
    ax.set_xticks(range(1, len(groups) + 1), list(groups))
    ax.set(title="Длина лепестка по видам Iris", xlabel="Вид", ylabel="Длина лепестка, см")
    save_png("04_petal_length_boxplot", fig)


def plot_petal_scatter(groups):
    title = "Связь длины и ширины лепестка Iris"
    xlabel, ylabel = "Длина лепестка, см", "Ширина лепестка, см"
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    interactive = go.Figure()
    for species, part in groups.items():
        x, y = part["petal_length"], part["petal_width"]
        color = SPECIES_COLORS[species]
        ax.scatter(x, y, color=color, alpha=0.8, label=species)
        interactive.add_scatter(x=x.tolist(), y=y.tolist(), mode="markers", name=species,
                                marker={"color": color, "opacity": 0.8})
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.legend(title="Вид")
    save_png("05_petal_scatter", fig)
    interactive.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel, legend_title="Вид")
    save_html("05_petal_scatter", interactive)


def plot_correlations(correlations):
    values = correlations.to_numpy()
    labels = correlations.columns.tolist()
    title = "Корреляции Пирсона между измерениями Iris"
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    heatmap = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r")
    fig.colorbar(heatmap, ax=ax, label="r")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set(title=title, xlabel="Признак", ylabel="Признак")
    for (row, column), value in np.ndenumerate(values):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.65 else "black")
    save_png("06_pearson_heatmap", fig)

    interactive = go.Figure(go.Heatmap(
        z=values.tolist(), x=labels, y=labels, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
        texttemplate="%{z:.2f}", colorbar={"title": "r"},
    ))
    interactive.update_layout(title=title, xaxis_title="Признак", yaxis_title="Признак")
    interactive.update_yaxes(autorange="reversed")
    save_html("06_pearson_heatmap", interactive)


def plot_ecdf(name, series, colors, title, xlabel, threshold=None):
    lower = min(values.min() for values in series.values())
    upper = max(values.max() for values in series.values())
    margin = 0.04 * (upper - lower)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, values in series.items():
        unique, counts = np.unique(values, return_counts=True)
        cumulative = counts.cumsum() / len(values)
        color = colors[label]
        ax.step(np.r_[lower - margin, unique, upper + margin], np.r_[0, cumulative, 1],
                where="post", color=color, label=label)
        median = values.median()
        ax.axvline(median, color=color, ls=":", alpha=0.8)
        ax.scatter(median, (values <= median).mean(), color=color, s=22, zorder=3)
    ax.axhline(0.5, color="gray", ls="--", lw=1, label="Доля 0,5")
    if threshold is not None:
        ax.axvline(threshold, color="black", ls="--", lw=1, label=f"{threshold:g} см")
    ax.set(title=title, xlabel=xlabel, ylabel="Накопленная доля наблюдений",
           xlim=(lower - margin, upper + margin), ylim=(-0.025, 1.025), yticks=np.linspace(0, 1, 11))
    ax.legend(loc="lower right")
    save_png(name, fig)


def plot_bootstrap(estimates, original, n):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
    fig.suptitle(f"Бутстреп длины лепестка virginica, {len(estimates)} повторов по {n} растений")
    bounds = (estimates.to_numpy().min(), estimates.to_numpy().max())
    for ax, key, title, color in zip(axes, ("mean", "median"), ("Среднее", "Медиана"), ("A", "B")):
        ax.hist(estimates[key], bins=25, range=bounds, color=SAMPLE_COLORS[color], edgecolor="white")
        ax.axvline(original[key], color="black", ls="--", label=f"Исходное значение {original[key]:.3f} см")
        ax.set(title=title, xlabel="Длина лепестка, см", ylabel="Число повторов")
        ax.legend()
    save_png("09_bootstrap", fig)
