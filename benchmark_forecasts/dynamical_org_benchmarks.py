"""Download 00 UTC ECMWF IFS ENS forecasts for benchmarking the main model"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import time

import dynamical_catalog
from icechunk import IcechunkError
import numpy as np
import pandas as pd
import xarray as xr

from config import OUTPUT
from . import BENCHMARK_DIR, IFS_DATASET, IFS_FOLDER, ROOT


START_DATE = "2020-10-15"
END_DATE = "2026-11-30"
LEAD_TIMES = pd.timedelta_range("0h", "120h", freq="3h")
FIELDS = {
    "t2m": ("temperature_2m",),
    "ws100": ("wind_u_100m", "wind_v_100m"),
    "ssrd": ("downward_short_wave_radiation_flux_surface",),
}


@contextmanager
def _output_lock(root):
    # The OS releases this lock if the process exits between writing and replacing a file.
    with (root / "_download.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {root}; check for another downloader") from exc
        yield


def read_panel(manifest_path):
    panel = json.loads(manifest_path.read_text(encoding="utf-8"))["panel"]
    cities = panel["locations"]
    metadata = panel["location_metadata"]
    coordinates = {"location": cities}
    points = tuple(
        xr.DataArray([metadata[city][axis] for city in cities], coords=coordinates, dims="location")
        for axis in ("latitude", "longitude")
    )
    fields = [field for variable in panel["variables"] for field in FIELDS[variable]]
    return points, fields


def prepare_dataset(source, points, fields):
    latitude, longitude = points
    if float(source.longitude.min()) >= 0:
        longitude = longitude % 360
    if not source.indexes["init_time"].is_unique:
        raise ValueError(f"{IFS_DATASET} has duplicate initialization timestamps")
    if not np.array_equal(source.ensemble_member.values, np.arange(51)):
        raise ValueError(f"{IFS_DATASET} does not expose the expected ensemble members")

    ds = source[fields].sel(lead_time=slice(LEAD_TIMES[0], LEAD_TIMES[-1]))
    if not np.array_equal(ds.lead_time.values, LEAD_TIMES.values):
        raise ValueError(f"{IFS_DATASET} does not expose the expected native lead steps")
    ds = ds.drop_vars(["expected_forecast_length", "ingested_forecast_length"], errors="ignore")
    return ds, (latitude, longitude)


def select_points(ds, points):
    # Subset initialization and lead times before building the paired city index.
    latitude, longitude = points
    return ds.sel(latitude=latitude, longitude=longitude).transpose(
        "init_time", "lead_time", "ensemble_member", "location"
    )


def write_netcdf(batch, path, manifest_path):
    manifest_path = manifest_path.resolve()
    if manifest_path.is_relative_to(ROOT):
        manifest_path = manifest_path.relative_to(ROOT)
    batch = batch.drop_encoding()
    batch.attrs.update(
        source_provider="dynamical.org",
        source_dataset=IFS_DATASET,
        forecast_producer="ECMWF",
        benchmark_panel=manifest_path.as_posix(),
        retrieved_utc=pd.Timestamp.now(tz="UTC").isoformat(),
    )
    for item in (batch, *batch.variables.values()):
        for key, value in item.attrs.items():
            if isinstance(value, dict):
                item.attrs[key] = json.dumps(value)
            elif isinstance(value, (bool, np.bool_)):
                item.attrs[key] = int(value)
    # Explicit CF units avoid the inherited Zarr fill values and xarray's
    # native timedelta dtype conflict when reopening these NetCDF files.
    batch.lead_time.encoding.update(units="seconds", dtype="float64")
    encoding = {
        field: {"zlib": True, "complevel": 4, "shuffle": True, "fletcher32": True}
        for field in batch.data_vars
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".nc.tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        batch.to_netcdf(temporary, engine="netcdf4", encoding=encoding)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def complete_file(path, ds, times):
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path, engine="netcdf4", decode_timedelta=True) as saved:
            expected_valid = times.to_numpy()[:, None] + ds.lead_time.values
            coordinates = ("lead_time", "ensemble_member", "location", "latitude", "longitude")
            return (
                saved.attrs.get("source_dataset", saved.attrs.get("dataset_id")) == IFS_DATASET
                and set(saved.data_vars) == set(ds.data_vars)
                and all(
                    saved[field].dims == ds[field].dims and saved[field].dtype == ds[field].dtype
                    for field in ds.data_vars
                )
                and np.array_equal(saved.init_time.values, times.values)
                and np.array_equal(saved.valid_time.values, expected_valid)
                and all(
                    np.array_equal(saved[name].values, ds[name].values)
                    for name in coordinates
                )
            )
    except (OSError, ValueError, KeyError) as exc:
        print(f"Rebuilding {path.name}: {exc}", flush=True)
        return False


def read_initialization(ds, points, init_time):
    for attempt in range(1, 4):
        try:
            run = ds.sel(init_time=slice(init_time, init_time))
            selected = select_points(run, points).load()
            return selected.assign_coords(valid_time=selected.init_time + selected.lead_time)
        except (IcechunkError, OSError, RuntimeError) as exc:
            if attempt == 3:
                raise
            print(f"{init_time}: attempt {attempt} failed ({exc}); retrying", flush=True)
            time.sleep(10 * attempt)


def download_month(ds, points, times, path, manifest_path):
    template = select_points(ds.isel(init_time=slice(0, 0)), points)
    if complete_file(path, template, times):
        print(f"  {path.stem}: complete", flush=True)
        return

    print(f"  {path.stem}: {len(times)} initializations", flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        batches = list(workers.map(lambda init_time: read_initialization(ds, points, init_time), times))
    write_netcdf(xr.concat(batches, dim="init_time"), path, manifest_path)
    if not complete_file(path, template, times):
        raise ValueError(f"Monthly file failed verification: {path}")


def available_times(source, month):
    expected = pd.date_range(START_DATE, END_DATE, freq="D")
    if month is not None:
        expected = expected[expected.to_period("M") == month]
    indexed = source.indexes["init_time"]
    missing = expected.difference(indexed)
    if len(missing):
        print(f"  {len(missing)} expected initializations absent from the source index:", flush=True)
        for date in missing:
            print(f"    {date} UTC", flush=True)
    return expected.intersection(indexed, sort=False)


def download_archive(manifest_path, output_dir, month):
    points, fields = read_panel(manifest_path)
    directory = output_dir / IFS_FOLDER
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Opening {IFS_DATASET}", flush=True)
    with _output_lock(directory), dynamical_catalog.open(IFS_DATASET, chunks=None) as source:
        ds, points = prepare_dataset(source, points, fields)
        dates = available_times(source, month)
        if dates.empty:
            print("  No indexed initializations for this selection.", flush=True)
        periods = dates.to_period("M")
        for period in periods.unique():
            download_month(ds, points, dates[periods == period], directory / f"{period}.nc", manifest_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=OUTPUT)
    parser.add_argument("--month", metavar="YYYY-MM", help="Download one initialization month")
    parser.add_argument("--output-dir", type=Path, default=BENCHMARK_DIR)
    args = parser.parse_args(argv)
    month = None
    if args.month is not None:
        try:
            month = pd.Period(args.month, freq="M")
        except ValueError:
            parser.error("--month must be YYYY-MM")
        if str(month) != args.month:
            parser.error("--month must be YYYY-MM")
    download_archive(args.experiment / "manifest.json", args.output_dir, month)


if __name__ == "__main__":
    main()
