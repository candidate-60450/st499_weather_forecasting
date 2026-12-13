"""Shared ERA5 and forecasting settings."""

from datetime import date, timedelta
from pathlib import Path


# Configure start and end dates + data directory
START_DATE = "1970-01-01"
END_DATE = "2026-10-28"

# Data need a buffer to get the last hour of the model data for SSRD due to accumulation period standards
ERA5_DOWNLOAD_END_DATE = (date.fromisoformat(END_DATE) + timedelta(days=1)).isoformat()

# Data directory name in project root weather_data_YYYY-MM-DD_YYYY-MM-DD 
BASE_DIR = Path(__file__).resolve().parent
NETCDF_DIR = BASE_DIR / f"weather_data_{START_DATE}_{END_DATE}"

def city_filename(
    city: str,
    extension: str,
    *,
    start_date: str,
    end_date: str,
) -> str:
    """Standardize filenames for each location by its assigned name.
    We use city names and the .nc extension"""

    slug = city.lower().replace(" ", "_")
    return f"{slug}_era5_{start_date}_{end_date}.{extension}"


# Requested gridpoints (lat, lon). The CDS API has a 0.25 degree precision and returns the closest available point to the requested
MODEL_LOCATIONS = {
    "reykjavik": (64.1466, -21.9426),
    "dublin": (53.3498, -6.2603),
    "london": (51.5074, -0.1278),
    "oslo": (59.9139, 10.7522),
    "helsinki": (60.1699, 24.9384),
    "prague": (50.0755, 14.4378),
    "bern": (46.9480, 7.4474),
    "sarajevo": (43.8563, 18.4131),
    "moscow": (55.7520, 37.6178),
    "kyiv": (50.4501, 30.5234),
    "bucharest": (44.4268, 26.1025),
    "madrid": (40.4165, -3.7026),
    "lisbon": (38.7223, -9.1393),
    "rome": (41.9028, 12.4964),
    "athens": (37.9838, 23.7275),
}

MODEL_DATA = {
    "input_dir": NETCDF_DIR,
    "sample_start": "1970-01-01",
    "sample_end": "2014-12-31",
    "cities": list(MODEL_LOCATIONS),
}

# Map the NetCDF field names to the variable names used by CDS.
ERA5_VARIABLES = {
    "t2m": "2m_temperature",
    "u100": "100m_u_component_of_wind",
    "v100": "100m_v_component_of_wind",
    "ssrd": "surface_solar_radiation_downwards",
}

VARIABLES = {
    "t2m": {
        "label": "2m Temperature",
        "unit": "°C",
    },
    "ssrd": {
        "label": "Solar Radiation",
        "unit": "Wh/m² per day",
    },
    "ws100": {
        "label": "100m Wind Speed",
        "unit": "m/s",
    },
}

# Model fitting settings
MAR = {
    "maxiter": 1000,
    "tol": 1e-07,
    "n_starts": 2,
    "random_state": 123,
}

DCC_GARCH = {
    "maxiter": 450,
    "tol": 1e-07,
    "n_starts": 2,
    "demean": False,
    "rescale": True,
}

MATRIX_GARCH = {
    "demean": False,
    "rescale": True,
    "maxiter": 450,
    "n_starts": 2,
    "random_state": 123,
    "verbose": False,
}

# Experiment settings used by main.py.
OUTPUT = BASE_DIR / "results" / "model-run-main"
OOS_START = "2020-01-01"

# We forecast up to 5-days ahead
HORIZON = 5

# number of ensemble members for forecasting and simulations
MEMBERS = 100

# random seeds for simulation and forecast reproducibility
ROLLING_SEED = 123
SIMULATION_SEED = ROLLING_SEED + 1
SIMULATION_BATCH = 25
NONNEGATIVE_VARIABLES = ("ssrd", "ws100")

SEASONAL_COVARIANCE = {"enabled": True, "bandwidth": 15}
