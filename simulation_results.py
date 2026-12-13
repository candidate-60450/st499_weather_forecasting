"""Export the continuous-simulation diagnostics for Section 5.2."""

import calendar
import json

import numpy as np
import pandas as pd

from benchmark_forecasts.ifs_results import FOCUS, MODEL_MEMBERS
from benchmark_forecasts.ifs_results_latex import FIGURE_STYLE, FOCUS_LABEL, MODEL_COLOR, city_label, save_tex
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from weather_model import WeatherModel
from weather_model.data import model_days


START, END = "2020-01-01", "2025-12-31"
VARIABLES = ("t2m", "ssrd", "ws100")
LABELS = ("t2m", "ssrd", "100m ws")
UNITS = (r"$^{\circ}$C", r"kWh m$^{-2}$ day$^{-1}$", r"m s$^{-1}$")
BINS = (np.linspace(-40, 40, 81), np.linspace(0, 14, 57), np.linspace(0, 25, 51))
PAIRS = ((0, 1), (0, 2), (1, 2))
PAIR_LABELS = tuple(f"{LABELS[i]} & {LABELS[j]}" for i, j in PAIRS)
MONTHS = list(calendar.month_abbr)[1:]
MONOSPACE = {"fontfamily": "monospace", "fontweight": "normal"}


def load_simulations(experiment):
    manifest = json.loads((experiment / "manifest.json").read_text(encoding="utf-8"))
    panel = manifest["panel"]
    cities, variables = tuple(panel["locations"]), tuple(panel["variables"])
    if (manifest["status"] != "complete" or panel["timezone"] != "UTC"
            or len(cities) != 15 or "london" not in cities or set(variables) != set(VARIABLES)):
        raise ValueError("Expected a complete UTC simulation experiment with the 15-city panel")

    start, end = pd.to_datetime([START, END], utc=True)
    dates = model_days(start, end)
    origin = start - pd.Timedelta(days=1)
    variant = manifest["variants"][FOCUS]
    with np.load(experiment / manifest["calendar_file"]) as saved_calendar:
        observed_dates = pd.to_datetime(saved_calendar["observation_dates"], utc=True).as_unit("ns")
        simulation_dates = pd.to_datetime(saved_calendar["oos_dates"], utc=True).as_unit("ns")
    observed_rows = observed_dates.get_indexer(dates)
    if ((observed_rows < 0).any() or not simulation_dates[:len(dates)].equals(dates)
            or pd.Timestamp(manifest["simulation"]["origin"], tz="UTC") != origin):
        raise ValueError("Expected continuous simulations initialized on 2019-12-31 and ERA5 through 2025")

    observed = np.load(experiment / manifest["observations"]["path"], mmap_mode="r")
    paths = np.load(experiment / variant["simulation_path"], mmap_mode="r")
    panel_shape = (len(cities), len(variables))
    if (observed.shape != (len(observed_dates), *panel_shape)
            or paths.shape != (MODEL_MEMBERS, len(simulation_dates), *panel_shape)):
        raise ValueError("Observation and simulation arrays do not match the saved calendar and panel")

    fit = WeatherModel.load(experiment / variant["fits"][str(start.year)]["artifact"])
    if fit.training_end != origin or fit.schema.locations != cities or fit.schema.variables != variables:
        raise ValueError("The initial fit does not match the simulation origin and panel")

    # The first member throughout the diagnostics is the ERA5 reference.
    order = [variables.index(variable) for variable in VARIABLES]
    raw = np.concatenate((observed[observed_rows][None], paths[:, :len(dates)]), axis=0)[..., order]
    if not np.isfinite(raw).all():
        raise ValueError("Section 5.2 requires complete observations and simulations")
    adjusted = raw - fit.deterministic_mean.evaluate(dates)[..., order]
    raw[..., 1] /= 1_000  # Wh to kWh per square metre per day.
    return cities, dates, raw, adjusted


def plot_densities(path, cities, raw):
    for label, edges, values in zip(LABELS, BINS, np.moveaxis(raw, -1, 0), strict=True):
        if values.min() < edges[0] or values.max() > edges[-1]:
            raise ValueError(f"{label} falls outside the fixed Figure 5.2 bins")

    fig, axes = plt.subplots(len(cities), len(VARIABLES), sharex="col", figsize=(8.27, 11.69))
    fig.subplots_adjust(left=.16, right=.97, top=.96, bottom=.08, wspace=.37, hspace=.34)
    for var, (label, unit, edges) in enumerate(zip(LABELS, UNITS, BINS, strict=True)):
        axes[0, var].set_title(label, **MONOSPACE)
        axes[-1, var].set_xlabel(unit, fontsize=9)
        for city, ax in enumerate(axes[:, var]):
            densities = np.stack([np.histogram(series, bins=edges, density=True)[0]
                                  for series in raw[:, :, city, var]])
            low, high = np.quantile(densities[1:], [.025, .975], axis=0)
            ax.fill_between(edges, np.r_[low, low[-1]], np.r_[high, high[-1]],
                            step="post", color=MODEL_COLOR, alpha=.25, linewidth=0)
            ax.stairs(densities[0], edges, baseline=None, color="black", linewidth=.8)
            ax.set(xlim=(edges[0], edges[-1]), ylim=(0, 1.08 * max(densities[0].max(), high.max())))
            ax.tick_params(labelsize=7, length=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=2, prune="lower"))
            if var == 0:
                ax.set_ylabel(city_label(cities[city]), rotation=0, ha="right", va="center", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def correlations(values):
    """Compute one Pearson matrix per leading index, over the second-to-last axis."""
    centered = values - values.mean(axis=-2, keepdims=True)
    norm = np.linalg.norm(centered, axis=-2, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Pearson correlation requires each series to vary")
    unit = centered / norm
    return unit.swapaxes(-1, -2) @ unit


def monthly_correlations(values, dates):
    left, right = zip(*PAIRS, strict=True)
    return np.stack([
        correlations(values[:, dates.month == month].swapaxes(1, 2))[..., left, right]
        for month in range(1, 13)
    ])


def agreement(ax, observed, simulated):
    ax.plot([-1, 1], [-1, 1], color=".6", linewidth=.7, zorder=1)
    ax.scatter(observed, simulated.mean(axis=0), s=10, color=MODEL_COLOR, alpha=.65, linewidths=0, zorder=2)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1], aspect="equal")


def plot_monthly_agreement(path, monthly):
    fig, axes = plt.subplots(12, 3, sharex=True, sharey=True, figsize=(8.27, 11.69))
    fig.subplots_adjust(left=.15, right=.94, top=.96, bottom=.08, wspace=.08, hspace=.22)
    for pair, label in enumerate(PAIR_LABELS):
        axes[0, pair].set_title(label, **MONOSPACE)
        for month, ax in enumerate(axes[:, pair]):
            agreement(ax, monthly[month, 0, :, pair], monthly[month, 1:, :, pair])
            ax.set_aspect("auto")
            ax.tick_params(labelsize=7, length=2)
            if pair == 0:
                ax.set_ylabel(calendar.month_name[month + 1], rotation=0, ha="right",
                              va="center", fontsize=8)
    fig.supxlabel("ERA5 Pearson correlation", y=.035)
    fig.savefig(path)
    plt.close(fig)


def plot_spatial_agreement(path, adjusted):
    left, right = np.tril_indices(adjusted.shape[2], k=-1)
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(8.5, 3.2), layout="constrained")
    for var, ax in enumerate(axes):
        values = correlations(adjusted[..., var])[:, left, right]
        agreement(ax, values[0], values[1:])
        ax.set_title(LABELS[var], **MONOSPACE)
    fig.supxlabel("ERA5 Pearson correlation")
    fig.savefig(path)
    plt.close(fig)


def plot_london_correlations(path, monthly):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(8.5, 2.85), layout="constrained")
    months = np.arange(12)
    for pair, ax in enumerate(axes):
        observed, paths = monthly[:, 0, pair], monthly[:, 1:, pair]
        low, high = np.quantile(paths, [.025, .975], axis=1)
        ax.fill_between(months, low, high, color=MODEL_COLOR, alpha=.25, linewidth=0)
        ax.plot(months, paths.mean(axis=1), color=MODEL_COLOR, linestyle="--", linewidth=1.2)
        ax.plot(months, observed, color="black", linewidth=1.2)
        ax.set_title(PAIR_LABELS[pair], **MONOSPACE)
        ticks = [0, 3, 6, 9, 11]
        ax.set(xticks=ticks, xticklabels=[MONTHS[i] for i in ticks], xlim=(0, 11), ylim=(-1, 1))
    fig.savefig(path)
    plt.close(fig)


def write_london_table(path, london):
    stats = np.concatenate((
        london.mean(axis=1)[..., None],
        london.std(axis=1, ddof=1)[..., None],
        np.quantile(london, [.01, .05, .95, .99], axis=1).transpose(1, 2, 0),
    ), axis=-1)
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Observed and simulated marginal statistics in London, 2020--2025."
        r" Simulated entries average the statistic across the 100 paths.}",
        r"\label{tab:london-simulation-statistics}",
        r"\footnotesize",
        r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrrrrr@{}}",
        r"\toprule",
        r"Series & Mean & SD & $q_{.01}$ & $q_{.05}$ & $q_{.95}$ & $q_{.99}$ \\",
        r"\midrule",
    ]
    for var, (label, unit, digits) in enumerate(zip(LABELS, UNITS, (2, 3, 2), strict=True)):
        if var:
            lines.append(r"\addlinespace[2pt]")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{\texttt{{{label}}}}} ({unit})}} \\")
        for name, row in (("ERA5", stats[0, var]), (FOCUS_LABEL, stats[1:, var].mean(axis=0))):
            formatted = ["$" + f"{value:.{digits}f}" + "$" for value in row]
            lines.append(" & ".join([name, *formatted]) + r" \\")
    save_tex(path, [*lines, r"\bottomrule", r"\end{tabular*}", r"\end{table}"])


def generate_simulation_results(experiment, output_dir):
    cities, dates, raw, adjusted = load_simulations(experiment)
    london = raw[:, :, cities.index("london")]
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.style.context(FIGURE_STYLE, after_reset=True):
        plot_densities(output_dir / "simulation-unconditional-city-densities-a4.pdf", cities, raw)
        plot_monthly_agreement(output_dir / "prototype-within-city-monthly-agreement-a4.pdf",
                               monthly_correlations(adjusted, dates))
        plot_spatial_agreement(output_dir / "simulation-overall-between-city-anomaly-correlations.pdf", adjusted)
        plot_london_correlations(output_dir / "london-simulation-correlations.pdf",
                                 monthly_correlations(london[:, :, None, :], dates)[:, :, 0])
    write_london_table(output_dir / "london-simulation-statistics.tex", london)
