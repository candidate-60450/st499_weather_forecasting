# Probabilistic Forecasting and Simulation of Weather via Seasonal Matrix Time Series
This repository contains the replication code for the dissertation project for the ST499 module. The functionality for configuring and fitting a given weather model variant is handled by the `weather_model/` package.

## Set up the Python environment

Use Python 3.13. We recommend creating a virtual environment and activating it before installing the packages in [`requirements.txt`](requirements.txt).

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

With the environment active, install the dependencies.

```sh
python -m pip install -r requirements.txt
```

Activate `.venv` again in each new terminal before running the commands below.

## Quickstart

With the Python environment active, run these steps from the repository root using the settings in [`config.py`](config.py).

1. **Prepare the hourly ERA5 data.** If the configured city NetCDF files already exist and cover the required period, proceed to step 2. Otherwise, set up your CDS API credentials, accept the dataset terms, and run the downloader. It writes one NetCDF file per city to `NETCDF_DIR` and replaces any existing files at those paths. [Copernicus CDS API setup](https://cds.climate.copernicus.eu/en/how-to-api) · [ERA5 hourly time-series dataset](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries)

   ```sh
   python weather_data_capitals_ERA5.py
   ```

2. **Run the model experiment.** To reuse a completed experiment, proceed to step 3. For a new run, set `OUTPUT` to a directory that does not yet exist. The default is `results/model-run-2026-12-11/`. The command saves the fitted models, rolling forecasts, continuous simulations, and `manifest.json` there.

   ```sh
   python main.py
   ```

3. **Prepare the dynamical.org IFS ENS archive.** If you already have the monthly NetCDF files for the experiment's panel and evaluation period, proceed to step 4. The downloader reads the panel from the experiment manifest and saves the 00 UTC runs under `benchmark_data/dynamical-org/ifs_ens/time_optimized/`. Add `--month YYYY-MM` to download or refresh a single initialization month.

   ```sh
   python -m benchmark_forecasts.dynamical_org_benchmarks
   ```

4. **Export the forecast and simulation results.** This command compares the saved forecasts with the matching IFS ENS runs and evaluates the continuous simulations. It writes LaTeX tables and PDF figures to `results/Figures/`.

   ```sh
   python generate_results.py
   ```

Steps 3 and 4 both default to `OUTPUT` in `config.py`. To use another saved experiment, pass `--experiment path/to/experiment` to both commands.

## Load the data

### Download or locate the hourly ERA5 files

By default, [`config.py`](config.py) looks for one NetCDF per named location (city) in `weather_data_1970-01-01_2026-10-28/`. For example, London uses `london_era5_1970-01-01_2026-10-28.nc`. Point `MODEL_DATA["input_dir"]`.

To download the configured files, set up CDS API credentials and accept the dataset licence in the Climate Data Store. The download script refreshes existing files at the configured paths. [Copernicus CDS API setup](https://cds.climate.copernicus.eu/en/how-to-api), Then run:

```powershell
python weather_data_capitals_ERA5.py
```

### Build a `WeatherPanel` from ERA5

Use [`era5_daily.py`](era5_daily.py) to transform units and aggreagate the hourly ERA5 data. All of this is configurable. The example below loads two cities and keeps separate panels for fitting and forecast verification.

```python
from config import MODEL_DATA, VARIABLES
from era5_daily import load_training_and_holdout
from weather_model import PanelSchema, WeatherPanel

cities = ("london", "prague")
variables = ("t2m", "ssrd", "ws100")
data_config = {
    **MODEL_DATA,
    "cities": cities,
    "sample_start": "2010-01-01",
    "sample_end": "2019-12-31",
}
full_data, training_data, coordinates = load_training_and_holdout(
    data_config,
    variables,
    holdout_end="2020-01-31",
    include_location_metadata=True,
)
schema = PanelSchema(
    locations=cities,
    variables=variables,
    location_metadata=coordinates,
    variable_metadata={name: VARIABLES[name] for name in variables},
    timezone="UTC",
)
training_panel = WeatherPanel.from_city_data(training_data, schema)
full_panel = WeatherPanel.from_city_data(full_data, schema)
```

## Configure and fit a model variant

[`ModelSpec`](weather_model/specification.py) is used to configure the model stages. `VariableSpec` overrides fixed orders and regression order selection for a named variable.

| Stage | Settings |
| --- | --- |
| Deterministic mean | `trend_order` controls the polynomial trend and `mean_fourier_order` controls annual harmonics. Set `trend_order=0` for an intercept and `mean_fourier_order=0` to omit the seasonal mean. |
| Dynamic mean | `dynamic_mean="ar"` fits each location-variable series separately and uses `ar_order`. `"var"` fits the weather variables jointly at each location. `"mar"` fits a matrix autoregression across locations and variables. `"joint_var"` fits one VAR over all location-variable series. VAR, MAR and joint VAR use `order`. Set `selection="aic"` or `"bic"` with `max_lag` to select lags. |
| Seasonal scale | `seasonal_scale="fourier"` fits marginal seasonal variances using `variance_fourier_order`. Use a training window that covers all 365 calendar days after lagging. `"kernel"` smooths within-location seasonal covariance with `bandwidth` in days. `mar_seasonal_sd=True` also scales anomalies before the MAR fit. |
| Conditional scale | `scale_model` selects `"independent"` GARCH, `"dcc"` GARCH or `"matrix"` GARCH. Pass estimator settings with `scale_options` and MAR optimizer settings with `dynamic_options`. |
| Forecast output | `nonnegative_variables` floors the named variables at zero in the generated paths. We apply this to 100m wind speed and ssrd.|

`order_selection` accepts `trend`, `mean_fourier` and, with Fourier scale, `variance_fourier`. Each entry specifies `criterion` (`"aic"` or `"bic"`) and an inclusive `max_order`. Selection takes precedence over the fixed order for that stage. An override such as `VariableSpec(mean_fourier_order=2, order_selection={"mean_fourier": None})` fixes two harmonics for one variable even when the global specification selects the order. The `ar_order` override applies to AR only.

Using the ERA5 panels from above, fit a location-wise VAR with independent GARCH and request a five-day ensemble.

```python
from weather_model import ModelSpec, VariableSpec, WeatherModel

spec = ModelSpec(
    trend_order=0,
    order_selection={"mean_fourier": {"criterion": "bic", "max_order": 3}},
    variable_overrides={
        "t2m": VariableSpec(order_selection={"trend": {"criterion": "bic", "max_order": 2}}),
    },
    dynamic_mean="var",
    selection="bic",
    max_lag=4,
    seasonal_scale="kernel",
    bandwidth=15,
    scale_model="independent",
    scale_options={"demean": False, "rescale": True, "maxiter": 450},
    nonnegative_variables=("ssrd", "ws100"),
)
model = WeatherModel(spec).fit(training_panel)
forecast = model.predict(horizon=5, n_simulations=100, seed=123, return_paths=True)
print(forecast.summary.head())
print(model.fit_summary["selected_orders"])
```

The first lead follows `model.training_end` by one model day. `forecast.summary` contains the ensemble mean and central intervals by date, location and variable. `forecast.paths` has axes `(member, lead, location, variable)`. To forecast from a later origin with the same fit, pass `origin="2020-01-10", observations=full_panel` to `predict`. The observations update the forecast state through that origin. To reuse a fit, call `model.save("results/london-prague-fit")` with a new directory, then `WeatherModel.load("results/london-prague-fit")`.

`backtest(model, full_panel, ...)` rolls forecasts from a fixed fit. Pass a `ModelSpec` with `policy="expanding"` or `"rolling"` to refit, and specify the first forecast origin with `start`. The rolling policy also takes `training_window` in model days. Set `return_paths=True` to score ensembles with [`evaluate_forecasts`](forecast_evaluation.py).
