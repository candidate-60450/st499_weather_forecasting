from dataclasses import dataclass, field
import logging
from time import perf_counter

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

def model_days(start, end):
    dates = pd.date_range(start, end, freq="D").as_unit("ns")
    return dates[_model_day_mask(dates)]


def _model_day_mask(dates):
    return ~((dates.month == 2) & (dates.day == 29))


def model_date(value, timezone):
    date = pd.Timestamp(value)
    if pd.isna(date):
        raise ValueError("A model date is required")
    if date.tz is None and timezone is not None:
        date = date.tz_localize(timezone)
    elif date.tz is not None:
        if timezone is None:
            raise ValueError("A timezone-naive model requires timezone-naive dates")
        date = date.tz_convert(timezone)
    if date != date.normalize() or (date.month == 2 and date.day == 29):
        raise ValueError(f"{value} is not a model day")
    return date


def _ids(values):
    if isinstance(values, str):
        raise ValueError("Supply a sequence of axis IDs")
    values = tuple(values)
    if not values or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Axis IDs must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("Axis IDs must be unique")
    return values


@dataclass(frozen=True)
class PanelSchema:
    """Ordered axis IDs, metadata keyed by ID, and the daily calendar."""

    # NOTE: So the locations are identified by their names? What about (lat,lon) tuples?
    locations: tuple[str, ...]
    variables: tuple[str, ...]
    # NOTE: Don't understand the field() function and default_factory
    location_metadata: dict = field(default_factory=dict)
    variable_metadata: dict = field(default_factory=dict)
    timezone: str | None = None # NOTE: Isn't there a list of standard timezones?
    frequency: str = "D"
    exclude_february_29: bool = True

    def __post_init__(self):
        for axis in ("locations", "variables"):
            object.__setattr__(self, axis, _ids(getattr(self, axis)))
        if self.frequency != "D" or self.exclude_february_29 is not True:
            raise ValueError("The panel requires a daily calendar without February 29")

        # NOTE: I don't understand this snippet -> is this to catch errors somehow for invalid timezones?
        if self.timezone is not None:
            pd.Timestamp("2000-01-01", tz=self.timezone)
        for name, ids in (("location_metadata", self.locations),
                          ("variable_metadata", self.variables)):
            entries = getattr(self, name)
            if set(entries) - set(ids):
                raise ValueError(f"Unknown IDs in {name}")
            object.__setattr__(self, name, {key: dict(value) for key, value in entries.items()})

    @property
    def shape(self):
        return len(self.locations), len(self.variables)


@dataclass(frozen=True)
class WeatherPanel:
    """Daily values in (date, location, variable) order."""

    dates: pd.DatetimeIndex
    values: np.ndarray
    schema: PanelSchema

    def __post_init__(self):
        # NOTE: Why are we converting to nanosecond precision?
        dates = pd.DatetimeIndex(self.dates).as_unit("ns")
        timezone = str(dates.tz) if dates.tz is not None else None
        if timezone != self.schema.timezone:
            raise ValueError("Panel dates and schema must have the same timezone")
        dates = dates.normalize() # NOTE: What does this do?
        # NOTE: Are all these methods applicable to the DatetimeIndex pandas class?
        if not len(dates) or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("Panel dates must be nonempty, unique, and chronological")
        values = np.asarray(self.values, dtype=float)
        # NOTE: Don't understand the syntax *self.schema.shape -> what is * doing there?
        if values.shape != (len(dates), *self.schema.shape):
            raise ValueError("Expected values in (date, location, variable) order")
        keep = _model_day_mask(dates)
        if not keep.any():
            raise ValueError("The panel has no model days")
        values = values[keep]
        values.setflags(write=False)
        object.__setattr__(self, "dates", dates[keep])
        object.__setattr__(self, "values", values)

    # NOTE: What does the "cls" argument do and what is its type?
    # NOTE: What does the @classmethod decorator do?
    @classmethod
    def from_city_data(cls, city_data, schema=None):
        """Stack daily DataFrames keyed by location, using schema IDs if supplied."""
        locations = _ids(city_data)
        first = city_data[locations[0]]
        dates = pd.DatetimeIndex(first.index).normalize()
        if schema is None:
            timezone = str(dates.tz) if dates.tz is not None else None
            schema = PanelSchema(locations, tuple(first.columns), timezone=timezone)
        missing = set(schema.locations) - set(locations)
        if missing:
            raise ValueError(f"Missing locations: {sorted(missing)}")
        first = city_data[schema.locations[0]]
        dates = pd.DatetimeIndex(first.index).normalize()
        dates = dates[_model_day_mask(dates)].sort_values()
        started = perf_counter()
        logger.info("Building weather panel from %d locations and %d variables", *schema.shape)
        values = []
        for location in schema.locations:
            frame = city_data[location].copy(deep=False)
            frame.index = pd.DatetimeIndex(frame.index).normalize()
            if frame.columns.has_duplicates or frame.index.has_duplicates:
                raise ValueError(f"Duplicate dates or variables at {location}")
            frame = frame.loc[_model_day_mask(frame.index)]
            missing = set(schema.variables) - set(frame.columns)
            if missing:
                raise ValueError(f"Missing variables at {location}: {sorted(missing)}")
            if not frame.index.sort_values().equals(dates):
                raise ValueError(f"Dates at {location} do not match the panel calendar")
            values.append(frame.loc[dates, list(schema.variables)].to_numpy(dtype=float))
        panel = cls(dates, np.stack(values, axis=1), schema)
        logger.info("Prepared weather panel with %d model days in %.1f s",
                    len(panel.dates), perf_counter() - started)
        return panel

    def observations(self, dates, schema=None, *, allow_missing=False):
        """Align observations to a schema, optionally filling absent dates with NaN."""
        schema = self.schema if schema is None else schema
        if schema.timezone != self.schema.timezone:
            raise ValueError("Observation timezone does not match the fitted schema")
        axes = []
        for axis, meta in (("locations", "location_metadata"), ("variables", "variable_metadata")):
            incoming = getattr(self.schema, axis)
            required = getattr(schema, axis)
            missing = set(required) - set(incoming)
            if missing:
                raise ValueError(f"Missing {axis}: {sorted(missing)}")
            expected_metadata = getattr(schema, meta)
            actual_metadata = getattr(self.schema, meta)
            for key in required:
                expected = expected_metadata.get(key, {})
                actual = actual_metadata.get(key, {})
                if any(actual[field] != expected[field] for field in actual.keys() & expected.keys()):
                    raise ValueError(f"Conflicting metadata for {key}")
            axes.append([incoming.index(key) for key in required])
        positions = self.dates.get_indexer(dates)
        present = positions >= 0
        if not allow_missing and not present.all():
            raise ValueError(f"Missing model day {dates[~present][0]}")
        values = self.values[np.ix_(positions[present], *axes)]
        if not np.isfinite(values).all():
            raise ValueError("Required observations must be finite")
        if not present.all():
            aligned = np.full((len(dates), *schema.shape), np.nan)
            aligned[present] = values
            return aligned
        return values

    def window(self, dates):
        return WeatherPanel(dates, self.observations(dates), self.schema)


def variable_frames(values, dates, locations):
    return tuple(pd.DataFrame(values[:, :, j], index=dates, columns=locations)
                 for j in range(values.shape[2]))


def prepare_data_many(*variables: pd.DataFrame, align: str='strict',
                      missing: str='raise', transform: str='none'):
    """Align dates and locations, then stack frames as (date, location, variable)."""
    if not variables:
        raise ValueError('Supply at least one DataFrame')
    if any(not isinstance(frame, pd.DataFrame) for frame in variables):
        raise TypeError('Every variable must be a pandas DataFrame')
    first = variables[0]
    names = first.columns
    for frame in variables:
        if frame.columns.has_duplicates:
            raise ValueError('Location names must be unique')
        if len(frame.columns)<1 or set(frame.columns)!=set(names):
            raise ValueError('All DataFrames must have the same location columns')
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError('Indices must be strictly chronological without duplicates')
    if align == 'strict':
        if any(not frame.index.equals(first.index) for frame in variables[1:]):
            raise ValueError('Indices must match; use align="inner" explicitly')
        index = first.index
    elif align == 'inner':
        index = first.index
        for frame in variables[1:]:
            index = index.intersection(frame.index, sort=False)
    else:
        raise ValueError('align must be "strict" or "inner"')
    frames = [f.reindex(index=index, columns=names).astype(float)
              for f in variables]
    if transform == 'diff':
        frames = [f.diff() for f in frames]
    elif transform == 'log_return':
        if any((f <= 0).any().any() for f in frames):
            raise ValueError('log_return requires strictly positive series')
        frames = [np.log(f).diff() for f in frames]
    elif transform != 'none':
        raise ValueError('transform must be none, diff, or log_return')
    arr = np.stack([f.to_numpy() for f in frames], axis=-1)
    ok = np.isfinite(arr).all(axis=(1, 2))
    if missing == 'raise':
        if not ok.all():
            raise ValueError('Missing/nonfinite values; use missing="drop" to drop entire dates')
    elif missing == 'drop':
        arr = arr[ok]
        index = index[ok]
    else:
        raise ValueError('missing must be "raise" or "drop"')
    if len(arr) < 50:
        raise ValueError('At least 50 complete dates are required')
    logger.debug("Prepared %d dates, %d locations and %d variables (align=%s, missing=%s, transform=%s)",
                 *arr.shape, align, missing, transform)
    return arr, np.asarray(index), list(names)
