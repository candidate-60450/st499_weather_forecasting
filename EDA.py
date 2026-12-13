"""Generate EDA tables, figures and supplementary panels for the LaTeX project"""

from pathlib import Path
import calendar
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import PolyCollection

from weather_model import WeatherModel

ROOT = Path(__file__).resolve().parent
EXPORT = ROOT / "results" / "Figures"
RUN = ROOT / "results/model-run-2026-12-11"

LABELS = {"t2m": "t2m", "ssrd": "ssrd", "ws100": "100m ws"}
UNITS = {"t2m": "°C", "ssrd": "Wh m⁻² day⁻¹", "ws100": "m s⁻¹"}
TEX_UNITS = {"t2m": r"$^{\circ}$C", "ssrd": r"Wh m$^{-2}$ day$^{-1}$", "ws100": r"m s$^{-1}$"}
MONTHS = [calendar.month_abbr[m] for m in range(1, 13)]
CMAP = LinearSegmentedColormap.from_list("weather_corr", ["#2166AC", "#F7F7F7", "#B35806"])
STATS = ["mean", "sd", "p05", "median", "p95"]
HEADERS = ["Mean", "SD", "P5", "Median", "P95"]


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .6, "grid.alpha": .18, "grid.linewidth": .5,
        "pdf.fonttype": 42, "savefig.dpi": 180,
    })


def describe(s):
    return dict(n=len(s), mean=s.mean(), sd=s.std(ddof=1), p05=s.quantile(.05), median=s.median(), p95=s.quantile(.95))


def city_name(city):
    return "Reykjavik" if city == "reykjavik" else city.title()


def gridpoint_map(panel):
    outline = ROOT / "assets" / "eda" / "europe-land.json"
    polygons = json.loads(outline.read_text(encoding="utf-8"))["polygons"]
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.set_facecolor("#edf4f7")
    ax.add_collection(PolyCollection(polygons, facecolor="#f5f2e9", edgecolor="#a4a69e", linewidth=.45))
    ax.set(xlim=(-29, 43), ylim=(34, 69), aspect=1 / np.cos(np.deg2rad(51.5)))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    west_labels = {"dublin", "lisbon", "prague", "bern"}
    for city in panel["locations"]:
        point = panel["location_metadata"][city]
        longitude = (point["longitude"] + 180) % 360 - 180
        location = (longitude, point["latitude"])
        ax.scatter(*location, s=17, color="#245678", edgecolors="white", linewidths=.45, zorder=3)
        west = city in west_labels
        ax.annotate("Reykjavík" if city == "reykjavik" else city_name(city), location,
                    xytext=((-4 if west else 4), 2), textcoords="offset points",
                    ha="right" if west else "left", va="bottom", fontsize=8)
    fig.savefig(EXPORT / "model-gridpoints.pdf", bbox_inches="tight")
    plt.close(fig)


def histogram(fig, frame, *, show_ylabel=False):
    for ax, key in zip(fig.subplots(1, 3), frame):
        values = frame[key]
        ax.hist(values, bins=np.histogram_bin_edges(values, bins="fd"), weights=np.full(len(values), 100 / len(values)),
                color="#507D99", edgecolor="white", linewidth=.3)
        ax.set(title=LABELS[key], xlabel=UNITS[key])
        if key == "t2m":
            if show_ylabel:
                ax.set_ylabel("Days (%)")
        else:
            ax.set_xlim(left=0)
        ax.grid(axis="y")
        ax.set_axisbelow(True)


def heatmaps(fig, adjusted):
    axes = fig.subplots(3, 4)
    for month, ax in enumerate(axes.flat, 1):
        m = adjusted[adjusted.index.month == month].corr().to_numpy()
        cmap = CMAP.with_extremes(bad="#E8E8E8")
        im = ax.imshow(np.ma.array(m, mask=np.eye(3)), cmap=cmap, vmin=-1, vmax=1)
        ax.set(title=calendar.month_name[month],
               xticks=range(3), yticks=range(3),
               xticklabels=list(LABELS.values()), yticklabels=list(LABELS.values()))
        ax.tick_params(length=0, labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for r, c in zip(*np.tril_indices(3, -1)):
            ax.text(c, r, f"{m[r,c]:.2f}", ha="center", va="center",
                    fontsize=9, color="white" if abs(m[r,c]) > .65 else "#222222")
    fig.colorbar(im, ax=axes, location="bottom", shrink=.55, aspect=32,
                 ticks=[-1, -.5, 0, .5, 1], label="Pearson correlation")


def seasonal_profiles(raw, adjusted):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.7))
    fig.subplots_adjust(left=.085, right=.985, top=.94, bottom=.23, hspace=.45, wspace=.37)
    for i, (city, frame) in enumerate(raw.items()):
        monthly = frame.groupby(frame.index.month).mean()
        residual = adjusted[city]
        sd = residual.groupby(residual.index.month).std()
        for row, (stat, title) in enumerate([(monthly, "Mean"), (sd, "Mean-adjusted SD")]):
            for ax, key in zip(axes[row], frame):
                ax.plot(stat.index, stat[key], color=plt.get_cmap("tab20").colors[(2*i + i//10)%20],
                        marker=("o", "s", "^")[i//5], ls=("-", "--", "-.")[i//5],
                        markersize=3, lw=1.05, label=city_name(city))
                ax.set(title=f"{LABELS[key]} — {title}", ylabel=UNITS[key],
                       xticks=range(1, 13), xticklabels=MONTHS)
                ax.tick_params(axis="x", rotation=55)
                ax.grid(axis="y")
    # Setting an explicit lower bound freezes autoscaling, so apply it after all cities.
    for ax in (*axes[0, 1:], *axes[1]):
        ax.set_ylim(bottom=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.savefig(EXPORT / "seasonal_profiles.pdf")
    plt.close(fig)


def history(pdf, cities, series, holdout):
    fig, axes = plt.subplots(len(cities), 3, figsize=(11.69, 8.27), sharex=True,
                             sharey="col", layout="constrained")
    fig.suptitle("Daily ERA5 observations, 1970–2026\nShading marks the forecast period from January 2020")
    for row, city in enumerate(cities):
        frame = series[city]
        for j, (ax, key) in enumerate(zip(axes[row], frame)):
            ax.axvspan(holdout, frame.index[-1], color="#e6a54a", alpha=.28)
            ax.plot(frame.index, frame[key], color="#416783", lw=.28, rasterized=True)
            ax.set_xlim(frame.index[0], frame.index[-1])
            lo = min(s[key].min() for s in series.values())
            hi = max(s[key].max() for s in series.values())
            ax.set_ylim(lo-.03*(hi-lo), hi+.03*(hi-lo))
            if row == 0:
                ax.set_title(f"{LABELS[key]} ({UNITS[key]})")
            if j == 0:
                ax.set_ylabel(city_name(city))
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def tables(raw):
    exports = {}
    for key in LABELS:
        label = "eda-unconditional" + ("" if key == "t2m" else "-" + key)
        lines = [r"\begin{table}[htbp]\centering\small",
                 r"\caption{Unconditional statistics for " + LABELS[key] + " (" + TEX_UNITS[key] + "), 1970--2019.}",
                 rf"\label{{tab:{label}}}",
                 r"\begin{tabular}{lrrrrr}\toprule",
                 "Grid point & " + " & ".join(HEADERS) + r" \\ \midrule"]
        for city, frame in raw.items():
            stats = describe(frame[key])
            lines.append(city_name(city) + " & " + " & ".join(f"{stats[s]:.2f}" for s in STATS) + r" \\")
        lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
        exports[f"{label}.tex"] = "\n".join(lines) + "\n"
    return exports


def main():
    style()
    meta = json.loads((RUN/"manifest.json").read_text())
    cities = meta["panel"]["locations"]
    keys = meta["panel"]["variables"]
    dates = pd.to_datetime(np.load(RUN/"calendar.npz")["observation_dates"], utc=True)
    data = np.load(RUN/"observations.npy")
    expected = pd.date_range(meta["training_start"], meta["oos_end"], tz="UTC")
    expected = expected[~((expected.month == 2) & (expected.day == 29))]
    assert (dates == expected).all() and np.isfinite(data).all()
    train = dates <= pd.Timestamp(meta["initial_training_end"], tz="UTC")
    fit = WeatherModel.load(RUN/"var__matrix/fits/2020")
    assert tuple(cities) == fit.schema.locations and tuple(keys) == fit.schema.variables
    assert (fit.training_dates == dates[train]).all() and train.sum() == 18250
    anomalies = data[train] - fit.deterministic_mean.evaluate(dates[train])
    series = {c: pd.DataFrame(data[:, i], index=dates, columns=keys) for i, c in enumerate(cities)}
    raw = {c: s.loc[train] for c, s in series.items()}
    adjusted = {c: pd.DataFrame(anomalies[:, i], index=dates[train], columns=keys) for i,c in enumerate(cities)}
    EXPORT.mkdir(parents=True, exist_ok=True)
    table_exports = tables(raw)
    gridpoint_map(meta["panel"])
    seasonal_profiles(raw, adjusted)
    for draw, frame, name, size in [
        (histogram, raw["london"], "london_unconditional_distributions", (9.5, 3)),
        (heatmaps, adjusted["london"], "london_monthly_correlations", (9, 7.4)),
    ]:
        fig = plt.figure(figsize=size, layout="constrained")
        draw(fig, frame)
        fig.savefig(EXPORT / f"{name}.pdf")
        plt.close(fig)
    with PdfPages(EXPORT / "04-appendix.pdf") as pdf:
        for i in range(0, len(cities), 5):
            history(pdf, cities[i:i+5], series, dates[~train][0])
        for city in cities:
            if city == "london":
                continue
            fig = plt.figure(figsize=(8.27, 11.69), layout="constrained")
            fig.suptitle(f"{city_name(city)}, 1970–2019", fontsize=15)
            upper, lower = fig.subfigures(2, 1, height_ratios=(1, 2.8))
            upper.suptitle("Unconditional daily distributions", fontsize=12)
            lower.suptitle("Monthly correlations after deterministic mean adjustment", fontsize=12)
            histogram(upper, raw[city], show_ylabel=True)
            heatmaps(lower, adjusted[city])
            pdf.savefig(fig)
            plt.close(fig)

    for filename, table in table_exports.items():
        (EXPORT / filename).write_text(table, encoding="utf-8")


if __name__ == "__main__":
    main()

