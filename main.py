from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
import json
import logging
import os
from shutil import disk_usage
from time import perf_counter

# Limit the number of OpenBLAS threads to 1 to avoid overhead of synchronization
THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
if __name__ == "__main__":
    for setting in THREAD_SETTINGS:
        os.environ.setdefault(setting, "1")
import numpy as np


from config import (
    DCC_GARCH,
    END_DATE,
    HORIZON,
    MAR,
    MATRIX_GARCH,
    MEMBERS,
    MODEL_DATA,
    NONNEGATIVE_VARIABLES,
    OOS_START,
    OUTPUT,
    ROLLING_SEED,
    SEASONAL_COVARIANCE,
    SIMULATION_BATCH,
    SIMULATION_SEED,
    VARIABLES,
)
from era5_daily import load_training_and_holdout
from weather_model import ModelSpec, PanelSchema, VariableSpec, WeatherModel, WeatherPanel
from weather_model._artifact_codec import _digest
from weather_model.backtest import _fixed_orders
from weather_model.data import model_date, model_days
from weather_model.deterministic_mean import DeterministicMean
from weather_model.prediction import _paths, advance_to, initial_state
from weather_model.random_streams import POLICY


logger = logging.getLogger(__name__)


def model_grid():
    selection = {"criterion": "bic"}
    shared = {
        "trend_order": 0,
        "order_selection": {"mean_fourier": {**selection, "max_order": 3}},
        "variable_overrides": {
            "t2m": VariableSpec(order_selection={"trend": {**selection, "max_order": 2}}),
        },
        "selection": "bic",
        "max_lag": 4,
        "seasonal_scale": "kernel",
        "bandwidth": SEASONAL_COVARIANCE["bandwidth"],
        "nonnegative_variables": NONNEGATIVE_VARIABLES,
    }
    common_scale = {"demean": False, "rescale": True}
    scales = {
        "independent": {**common_scale, "maxiter": 450},
        "dcc": {**DCC_GARCH, **common_scale},
        "matrix": MATRIX_GARCH,
    }

    # return a dictionary of 12 model specs for each variant
    return {
        mean: {
            scale: ModelSpec(
                **shared,
                dynamic_mean=mean,
                mar_seasonal_sd=(mean == "mar"),
                dynamic_options=MAR if mean == "mar" else {},
                scale_model=scale,
                scale_options=options,
            )
            for scale, options in scales.items()
        }
        for mean in ("ar", "var", "mar", "joint_var")
    }

# Full run information
def write_manifest(output, manifest):
    pending = output / "manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(output / "manifest.json")

# NOTE: What is this for?
def fingerprint(path):
    return {"bytes": path.stat().st_size, "sha256": _digest(path)}


def load_panel(*, training_end=MODEL_DATA["sample_end"]):
    """Load model data from input directory into a WeatherPanel instance"""

    variables = tuple(VARIABLES)
    data, _, coordinates = load_training_and_holdout(
        {**MODEL_DATA, "sample_end": training_end}, variables, holdout_end=END_DATE,
        include_location_metadata=True,
    )
    schema = PanelSchema(
        tuple(MODEL_DATA["cities"]), variables, coordinates,
        {name: {"label": info["label"], "unit": info["unit"]} for name, info in VARIABLES.items()},
        timezone="UTC",
    )
    return WeatherPanel.from_city_data(data, schema)

# NOTE: What is this decorator and function for?
@contextmanager
def path_array(path, mode, *, shape=None):
    array = np.lib.format.open_memmap(path, mode=mode, dtype=np.float64, shape=shape)
    try:
        yield array
    finally:
        if mode != "r":
            array.flush()
        array._mmap.close()


def verify_paths(rolling, simulation, valid_leads, nonnegative_indexes=()):
    """After the results (forecasts, simulations) are generated, this function
    is used to make final checks before marking an experiment as complete:
    - All simulated values are finite
    - No NaN simulated values
    
    The function also flags where the problems are if it finds any"""

    with path_array(rolling, "r") as paths:
        for first in range(0, len(paths), 64):
            block = paths[first:first + 64]
            mask = valid_leads[first:first + 64]
            by_lead = block.swapaxes(1, 2)
            if not np.isfinite(by_lead[mask]).all() or not np.isnan(by_lead[~mask]).all():
                raise ValueError(f"Invalid rolling forecast values or padding in {rolling} at origin index {first}")
            if any((block[..., index] < 0).any() for index in nonnegative_indexes):
                raise ValueError(f"Negative postprocessed forecasts in {rolling} at origin index {first}")
    with path_array(simulation, "r") as paths:
        for first in range(0, len(paths), SIMULATION_BATCH):
            block = paths[first:first + SIMULATION_BATCH]
            if not np.isfinite(block).all():
                raise ValueError(f"Invalid continuous simulation values in {simulation} at member index {first}")
            if any((block[..., index] < 0).any() for index in nonnegative_indexes):
                raise ValueError(f"Negative postprocessed simulations in {simulation} at member index {first}")


def run_experiment(panel, output, grid, *, training_end, oos_start, members=MEMBERS, horizon=HORIZON):
    """Run and write all model fits and paths into the output directory."""

    # We use UTC timezone throughout the paper
    timezone_name = panel.schema.timezone
    initial_end = model_date(training_end, timezone_name)
    start = model_date(oos_start, timezone_name)

    # NOTE: Is this error handling necessary at all?
    if start.month != 1 or start.day != 1 or start <= panel.dates[0]:
        raise ValueError("The out-of-sample window must start on January 1 after the start of training")
    if not panel.dates.equals(model_days(panel.dates[0], panel.dates[-1])) or not np.isfinite(panel.values).all():
        raise ValueError("The panel must have a complete model calendar and finite values")
    first_oos = panel.dates.get_loc(start)
    if panel.dates[first_oos - 1] != initial_end:
        raise ValueError("The first out-of-sample target must immediately follow the initial training window")

    
    targets = panel.dates[first_oos:]
    origins = panel.dates[first_oos - 1:-1]
    year = targets.year.to_numpy()
    years = np.unique(year)
    lead = np.arange(1, horizon + 1)
    target_index = np.arange(len(origins))[:, None] + lead - 1
    valid_leads = target_index < len(targets)
    target_index[~valid_leads] = -1
    rolling_shape = (len(origins), members, horizon, *panel.schema.shape)
    simulation_shape = (members, len(targets), *panel.schema.shape)
    variant_count = sum(len(scales) for scales in grid.values())
    raw_bytes = variant_count * np.dtype(np.float64).itemsize * (
        np.prod(rolling_shape).item() + np.prod(simulation_shape).item()
    )

    # NOTE: Is this a necessary error handling for our model?
    if disk_usage(output).free < raw_bytes:
        raise OSError(f"At least {raw_bytes:,} free bytes are required for the raw caches")
    logger.info("Preparing %d variants over %d annual windows and %d forecast origins (%.2f GB of paths)",
                variant_count, len(years), len(origins), raw_bytes / 1e9)

    variants = {}

    # Information for experiment examination
    manifest = {
        "schema_version": 1,
        "status": "incomplete",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "panel": asdict(panel.schema),
        "training_start": panel.dates[0].date().isoformat(),
        "initial_training_end": initial_end.date().isoformat(),
        "oos_start": start.date().isoformat(),
        "oos_end": targets[-1].date().isoformat(),
        "annual_policy": "Expanding refits through the first origin of each forecast year. "
                         "BIC orders selected once on the initial window.",
        "calendar_file": "calendar.npz",
        "calendar_notes": "Dates use the panel timezone and exclude February 29. "
                          "target_index indexes oos_dates and equals -1 for padded leads. "
                          "fit_year is the year of the lead-1 target at each origin.",
        "observations": {"path": "observations.npy", "axes": ["observation_date", "location", "variable"]},
        "rolling": {"axes": ["origin", "member", "lead", "location", "variable"], "shape": rolling_shape,
                    "dtype": "float64", "invalid_leads": "NaN"},
        "simulation": {"axes": ["member", "oos_date", "location", "variable"], "shape": simulation_shape,
                       "dtype": "float64", "origin": initial_end.date().isoformat(),
                       "uses_oos_observations": False},
        "raw_path_bytes": raw_bytes,
        "random_streams": {"policy": POLICY, "rolling_seed": ROLLING_SEED, "simulation_seed": SIMULATION_SEED,
                           "stream_id": "2 * origin.toordinal()", "members_shared_across_variants": True},
        "variants": variants,
        "provenance": {"align_solar_day": True},
    }
    started = perf_counter()

    # Define paths for the model artifacts for each variant
    for mean, scales in grid.items():
        for scale, spec in scales.items():
            name = f"{mean}__{scale}"
            variants[name] = {
                "specification": asdict(spec),
                "rolling_path": f"{name}/rolling.npy",
                "simulation_path": f"{name}/simulation.npy",
                "fits": {},
            }
    write_manifest(output, manifest)

    # save the data snapshot into numpy arrays
    np.savez(
        output / "calendar.npz", observation_dates=panel.dates.to_numpy(dtype="datetime64[D]"),
        oos_dates=targets.to_numpy(dtype="datetime64[D]"),
        origins=origins.to_numpy(dtype="datetime64[D]"),
        member=np.arange(members), lead=lead, target_index=target_index, fit_year=year,
    )
    np.save(output / "observations.npy", panel.values)

    # Create a separate directory for each model variant
    for variant in variants.values():
        rolling = output / variant["rolling_path"]
        rolling.parent.mkdir()
        with path_array(rolling, "w+", shape=rolling_shape):
            pass

    first_scale_specs = next(iter(grid.values()))
    deterministic_spec = next(iter(first_scale_specs.values()))
    fixed_regressions, fixed_lags = {}, {}

    # Yearly refit of models
    for window, forecast_year in enumerate(years):
        indexes = np.flatnonzero(year == forecast_year)
        end = origins[indexes[0]]
        stop = first_oos + indexes[0]
        dates, values = panel.dates[:stop], panel.values[:stop]
        if dates[-1] != end or (end.month, end.day) != (12, 31):
            raise ValueError(f"Unexpected training cutoff for forecast year {forecast_year}: {end}")
        logger.info("Forecast year %d: training through %s", forecast_year, end.date())
        fit_start = perf_counter()

        # Trend and seasonal mean component fit
        deterministic = DeterministicMean.fit(values, dates, panel.schema, deterministic_spec, fixed_regressions)
        if window == 0:
            fixed_regressions = deterministic.orders
        logger.info("Shared deterministic mean fitted in %.1f s", perf_counter() - fit_start)

        # Fit the autoregressive, seasonal scale, and GARCH components
        for mean, scales in grid.items():
            fit_start = perf_counter()
            logger.info("Fitting %s mean and kernel scale for %d", mean, forecast_year)
            stages = WeatherModel(next(iter(scales.values())))._fit_mean(
                values, dates, panel.schema, deterministic, fixed_lags.get(mean),
            )
            mean_seconds = perf_counter() - fit_start

            # covariance model
            for scale, spec in scales.items():
                name = f"{mean}__{scale}"
                variant = variants[name]
                logger.info("Fitting %s for %d", name, forecast_year)

                # Fit covariance model variant
                fit_start = perf_counter()
                model = WeatherModel(spec)._fit_scale(stages, dates, panel.schema)
                scale_seconds = perf_counter() - fit_start
                if window == 0 and mean not in fixed_lags:
                    fixed_lags[mean] = _fixed_orders(model)
                artifact = f"{name}/fits/{forecast_year}"
                if not np.isfinite(model.scale_model.loglikelihood):
                    raise ValueError(f"Nonfinite GARCH likelihood for {name} in {forecast_year}")
                model.save(output / artifact)
                model = WeatherModel.load(output / artifact)

                # Information about model fitting procedure
                fit = {
                    "artifact": artifact,
                    "training_end": end.date().isoformat(),
                    "dynamic_converged": model.dynamic_mean.converged,
                    "dynamic_diagnostics": model.dynamic_mean.diagnostics,
                    "garch_converged": model.scale_model.converged,
                    "garch_loglikelihood": model.scale_model.loglikelihood,
                    "garch_optimizer": model.scale_model.optimizer,
                    "seconds_mean_and_kernel": round(mean_seconds, 3),
                    "seconds_garch": round(scale_seconds, 3),
                }
                if fit["dynamic_converged"] is False or not fit["garch_converged"]:
                    logger.warning("Convergence flag for %s in %d (see manifest and artifact)", name, forecast_year)

                # Generate forecasts and simulations
                forecast_start = perf_counter()
                state = initial_state(model)
                if window == 0:
                    with path_array(output / variant["simulation_path"], "w+", shape=simulation_shape) as paths:
                        _paths(model, state, targets, 0, SIMULATION_SEED, SIMULATION_BATCH, paths, logging.INFO)
                with path_array(output / variant["rolling_path"], "r+") as paths:
                    for index in indexes:
                        state = advance_to(model, state, origins[index], panel)
                        count = int(valid_leads[index].sum())
                        paths[index, :, count:] = np.nan
                        _paths(model, state, targets[index:index + count], 0, ROLLING_SEED,
                               members, paths[index, :, :count], logging.DEBUG)
                fit["seconds_paths"] = round(perf_counter() - forecast_start, 3)
                variant["fits"][str(forecast_year)] = fit
                write_manifest(output, manifest)
                logger.info("Saved %s for %d (%.1f s GARCH fit and %.1f s paths)",
                            name, forecast_year, scale_seconds, fit["seconds_paths"])

    for name, variant in variants.items():

        logger.info("Verifying cached paths for %s", name)

        rolling, simulation = (output / variant[key] for key in ("rolling_path", "simulation_path"))
        indexes = tuple(panel.schema.variables.index(variable)
                        for variable in variant["specification"]["nonnegative_variables"])

        # Final checks on forecasted and simulated values
        verify_paths(rolling, simulation, valid_leads, indexes)
        variant["files"] = {path.name: fingerprint(path) for path in (rolling, simulation)}

    manifest["shared_files"] = {name: fingerprint(output / name) for name in ("observations.npy", "calendar.npz")}
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["seconds_experiment"] = round(perf_counter() - started, 3)
    manifest["status"] = "complete"
    write_manifest(output, manifest)

    logger.info("Verified %d fits and all paths in %s", len(years) * variant_count, output)


def main():

    # start of out of sample period (2020-01-01 UTC for the paper)
    oos_start = date.fromisoformat(OOS_START)

    # NOTE: Do we need this error handler?
    if (oos_start.month, oos_start.day) != (1, 1):
        raise ValueError("OOS_START must be January 1")

    # Training end 2019-12-31 UTC
    training_end = (oos_start - timedelta(days=1)).isoformat()

    # create output directory if it doesn't exist
    output = OUTPUT.resolve()
    output.mkdir(parents=True, exist_ok=False)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")],
    )

    write_manifest(output, {"schema_version": 1, "status": "incomplete"})

    # Load data, fit all model variants and generate results
    panel = load_panel(training_end=training_end)
    run_experiment(panel, output, model_grid(), training_end=training_end, oos_start=oos_start)

if __name__ == "__main__":
    main()
