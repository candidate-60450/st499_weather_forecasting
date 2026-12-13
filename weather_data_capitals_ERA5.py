"""This module is used to configure and download ERA5 ground truth data NetCDF files for each location
modeled."""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
import zipfile
import cdsapi

from config import (
    BASE_DIR, END_DATE, ERA5_DOWNLOAD_END_DATE, ERA5_VARIABLES,
    MODEL_LOCATIONS, NETCDF_DIR, START_DATE, city_filename,
)


logger = logging.getLogger(__name__)


def download_city_era5_timeseries(
    client, # CDS API client instance
    city: str,
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    out_dir: Path,
    zip_dir: Path,
    *,
    download_end_date: str,
):
    """
    Request ERA5 single-levels time-series data for a single city and period,
    download as ZIP, extract the .nc, rename it, and store in out_dir.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_dir.mkdir(parents=True, exist_ok=True)

    target_nc_path = out_dir / city_filename(
        city, "nc", start_date=start_date, end_date=end_date
    )
    started = time.perf_counter()
    logger.info(
        "Requesting ERA5 for %s (lat=%.4f, lon=%.4f), %s through %s",
        city, lat, lon, start_date, download_end_date,
    )

    request = {
        "variable": list(ERA5_VARIABLES.values()),
        "date": f"{start_date}/{download_end_date}",
        "location": {
            "latitude": lat,
            "longitude": lon,
        },
        # CDS returns the NetCDF inside a ZIP even when no archive format is requested.
        "data_format": "netcdf",
    }

    with TemporaryDirectory(dir=zip_dir) as download_dir:
        zip_path = Path(download_dir) / target_nc_path.with_suffix(".zip").name
        client.retrieve("reanalysis-era5-single-levels-timeseries", request, str(zip_path))

        with zipfile.ZipFile(zip_path) as archive:
            members = archive.namelist()
            nc_members = [name for name in members if name.lower().endswith(".nc")]
            if len(nc_members) != 1:
                raise RuntimeError(f"Expected one .nc file inside {zip_path}; members: {members}")

            # Stage on the destination filesystem so replacement is atomic.
            destination = NamedTemporaryFile(dir=out_dir, suffix=".part.nc", delete=False)
            staging_path = Path(destination.name)
            try:
                with destination, archive.open(nc_members[0]) as source:
                    shutil.copyfileobj(source, destination)
                staging_path.replace(target_nc_path)
            finally:
                staging_path.unlink(missing_ok=True)

    logger.info("Saved ERA5 NetCDF for %s to %s in %.1f s", city, target_nc_path, time.perf_counter() - started)


def main():
    started = time.perf_counter()
    city_count = len(MODEL_LOCATIONS)
    logger.info(
        "Refreshing ERA5 for %d cities and %d variables, %s through %s, in %s",
        city_count, len(ERA5_VARIABLES), START_DATE, ERA5_DOWNLOAD_END_DATE, NETCDF_DIR,
    )
    temp_zip_dir = BASE_DIR / "weather_data_zip"
    client = cdsapi.Client(timeout=60, retry_max=3, sleep_max=30)

    for city, (lat, lon) in MODEL_LOCATIONS.items():
        download_city_era5_timeseries(
            client=client,
            city=city,
            lat=lat,
            lon=lon,
            start_date=START_DATE,
            end_date=END_DATE,
            out_dir=NETCDF_DIR,
            zip_dir=temp_zip_dir,
            download_end_date=ERA5_DOWNLOAD_END_DATE,
        )
        time.sleep(1)

    logger.info("Completed ERA5 refresh for %d cities in %.1f s", city_count, time.perf_counter() - started)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
    main()
