"""Load and aggregate hourly ERA5 NetCDFs for daily analyses."""

from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import xarray as xr

from config import END_DATE, ERA5_VARIABLES, START_DATE
from config import city_filename

logger = logging.getLogger(__name__)

WIND_COMPONENTS = {"ws100": ("u100", "v100"), "ws10": ("u10", "v10")}


@dataclass(frozen=True)
class DailyCityData:
    frame: pd.DataFrame
    source: Path
    coordinates: dict[str, float]
    hourly_count: int


def load_city_daily(
    input_dir: Path,
    city: str,
    start: str,
    end: str,
    variables: Iterable[str] | None = None,
) -> DailyCityData:
    """Load one city for an inclusive range of UTC days from the configured source period.

    SSRD uses intervals ending at 01:00 through the following 00:00, all
    read from the city's NetCDF file.
    """
    requested = tuple(variables) if variables is not None else None
    hourly_fields = tuple(ERA5_VARIABLES)
    if requested is not None:
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("Variables must be nonempty and unique")
        unknown = set(requested).difference(ERA5_VARIABLES, WIND_COMPONENTS)
        if unknown:
            raise ValueError(f"Unknown ERA5 variables: {sorted(unknown)}")
        hourly_fields = tuple(dict.fromkeys(
            field for name in requested for field in WIND_COMPONENTS.get(name, (name,))
        ))

    start_day, end_day = pd.Timestamp(start), pd.Timestamp(end)
    if (
        pd.isna(start_day) or pd.isna(end_day)
        or start_day.tz is not None or end_day.tz is not None
        or start_day != start_day.normalize() or end_day != end_day.normalize()
        or start_day > end_day
    ):
        raise ValueError("ERA5 dates must be ordered UTC calendar dates")
    stop_day = end_day + pd.Timedelta(days=1)
    has_ssrd = "ssrd" in hourly_fields
    read_end = stop_day + pd.Timedelta(hours=int(has_ssrd))
    expected = pd.date_range(start_day, read_end, freq="h", inclusive="left")
    source = input_dir / city_filename(city, "nc", start_date=START_DATE, end_date=END_DATE)
    started = perf_counter()
    logger.info("Loading ERA5 for %s from %s (%s to %s)", city, source, start, end)
    with xr.open_dataset(source) as dataset:
        times = dataset.indexes.get("valid_time")
        if not isinstance(times, pd.DatetimeIndex) or not times.is_monotonic_increasing:
            raise ValueError(f"{source.name}: expected ordered valid_time timestamps")
        first = times.searchsorted(start_day)
        stop = times.searchsorted(read_end)
        if not times[first:stop].equals(expected):
            raise ValueError(f"{source.name}: incomplete or duplicate hourly timestamps for {start} through {end}")

        window = dataset.isel(valid_time=slice(first, stop))
        coordinates = _location_coordinates(window, source)
        # Point data can store latitude and longitude as singleton dimensions.
        spatial_dims = [name for name in ("latitude", "longitude") if name in window.dims]
        if spatial_dims:
            window = window.squeeze(spatial_dims)
        for field in hourly_fields:
            if field not in window.data_vars:
                raise ValueError(f"{source.name}: missing variable {field}")
            if window[field].dims != ("valid_time",):
                raise ValueError(f"{source.name}: expected one value per hour for {field}")
        frame = window[list(hourly_fields)].reset_coords(drop=True).astype("float64").to_dataframe()

    if has_ssrd:
        # SSRD is accumulated over the preceding hour. Assign it to the hour
        # it begins while retaining the timestamps of instantaneous fields.
        frame["ssrd"] = frame["ssrd"].shift(-1)
        frame = frame.iloc[:-1].copy()
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{source.name}: missing or nonfinite hourly values")
    logger.info("Aggregating %d hourly observations to UTC days for %s", len(frame), city)
    daily = _aggregate_daily(frame)
    if requested is not None:
        daily = daily[list(requested)]
    expected_days = pd.date_range(start_day, end_day, tz="UTC")
    if not daily.index.equals(expected_days) or not np.isfinite(daily.to_numpy()).all():
        raise ValueError(f"{source.name}: invalid daily coverage or nonfinite values")
    logger.info("Prepared %d daily observations for %s in %.1f s",
                len(daily), city, perf_counter() - started)
    return DailyCityData(daily, source, coordinates, len(expected))


def _aggregate_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a validated hourly window to UTC days in model units."""
    hourly.index = hourly.index.tz_localize("UTC")
    if "t2m" in hourly:
        hourly["t2m"] -= 273.15

    for speed, (u, v) in WIND_COMPONENTS.items():
        if u in hourly and v in hourly:
            hourly[speed] = np.hypot(hourly[u], hourly[v])

    methods = {field: "sum" if field == "ssrd" else "mean" for field in hourly}
    daily = hourly.resample("D").agg(methods)
    if "ssrd" in daily:
        daily["ssrd"] /= 3600  # Convert J/m² to Wh/m².
    return daily


def load_city_coordinates(input_dir: Path, city: str) -> dict[str, float]:
    """Return the coordinates recorded in a city's ERA5 response."""
    source = input_dir / city_filename(city, "nc", start_date=START_DATE, end_date=END_DATE)
    with xr.open_dataset(source) as dataset:
        return _location_coordinates(dataset, source)


def _location_coordinates(dataset: xr.Dataset, source: Path) -> dict[str, float]:
    coordinates = {}
    for name in ("latitude", "longitude"):
        if name not in dataset:
            raise ValueError(f"{source.name}: missing {name} coordinate")
        values = np.asarray(dataset[name].values, dtype=float).ravel()
        if not values.size or not np.isfinite(values).all() or not (values == values[0]).all():
            raise ValueError(f"{source.name}: expected one constant, finite {name}")
        if dataset.sizes.get(name, 1) != 1:
            raise ValueError(f"{source.name}: expected a single {name} grid coordinate")
        coordinates[name] = float(values[0])
    return coordinates


def exclude_leap_days(frame: pd.DataFrame) -> pd.DataFrame:
    dates = frame.index
    return frame.loc[~((dates.month == 2) & (dates.day == 29))]


def _load_cities(
    data_config: Mapping[str, Any],
    end: str,
    variables: tuple[str, ...] | None = None,
) -> dict[str, DailyCityData]:
    input_dir = Path(data_config["input_dir"])
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    start = data_config["sample_start"]
    cities = list(data_config["cities"])
    if not cities or len(set(cities)) != len(cities):
        raise ValueError("Configured cities must be nonempty and unique")
    started = perf_counter()
    logger.info("Loading daily ERA5 data for %d cities", len(cities))
    loaded = {
        city: load_city_daily(input_dir, city, start, end, variables)
        for city in cities
    }
    logger.info("Loaded daily ERA5 data for %d cities in %.1f s", len(loaded), perf_counter() - started)
    return loaded


def load_and_clean_data(data_config: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Return all supported daily fields by city on the UTC calendar."""
    loaded = _load_cities(data_config, data_config["sample_end"])
    return {city: result.frame for city, result in loaded.items()}


def load_training_and_holdout(
    data_config: Mapping[str, Any],
    variables: Iterable[str],
    *,
    holdout_end: str,
    include_location_metadata: bool = False,
) -> (
    tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]
    | tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, dict[str, float]]]
):
    """Return daily frames through holdout and for training, optionally with ERA5 grid coordinates."""
    if pd.Timestamp(holdout_end) < pd.Timestamp(data_config["sample_end"]):
        raise ValueError("holdout_end must cover the training sample")
    loaded = _load_cities(data_config, holdout_end, tuple(variables))
    logger.info("Removing leap days and splitting training and holdout data")
    data = {
        city: exclude_leap_days(result.frame).rename_axis(None)
        for city, result in loaded.items()
    }
    training = {
        city: frame.loc[data_config["sample_start"]:data_config["sample_end"]].copy()
        for city, frame in data.items()
    }
    first_city = next(iter(data))
    logger.info("Prepared %d training days and %d holdout days per city",
                len(training[first_city]), len(data[first_city]) - len(training[first_city]))
    if include_location_metadata:
        return data, training, {city: result.coordinates for city, result in loaded.items()}
    return data, training
