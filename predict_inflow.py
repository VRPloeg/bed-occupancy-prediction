__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import datetime
from typing import Literal

import numpy as np
import pandas as pd
import scipy as sp

# Reference date for second COVID-19 wave start
start_second_wave = pd.to_datetime("2020-08-07")

# Default number of days to predict into the future
number_of_days = 5


def mutate_df_new_admissions(df_new_admissions: pd.DataFrame) -> pd.DataFrame:
    """
    Augments new admissions DataFrame with helper columns:
    - "num"             : running index starting at 1
    - "weekend"         : indicator whether the date falls on a weekend (1) or not (0)

    Input:
    - df_new_admissions : DataFrame with at least a "date" column (dtype: datetime64)

    Output:
    - df                : Copy of input DataFrame with additional "num" and "weekend" columns
    """
    df = df_new_admissions.copy()
    df["num"] = range(1, len(df) + 1)
    df["weekend"] = df["date"].apply(lambda x: 1 if x.strftime("%A") in ["Saturday", "Sunday"] else 0)
    return df


def richards_curve_5(x: float | np.ndarray, Asym: float, K: float, Infl: float, M: float, RAsym: float = 0) -> float | np.ndarray:
    """
    Computes the 5-parameter Richards curve for growth modeling.

    Input:
    - x     : The input value(s), typically time (can be a float or numpy array)
    - Asym  : Asymptotic maximum value of the curve
    - K     : Growth rate parameter
    - Infl  : Inflection point (time of maximum growth rate)
    - M     : Shape parameter affecting symmetry of the curve
    - RAsym : Optional, vertical offset (default = 0)

    Output:
    - Computed curve value(s) of the Richards curve, corresponding to input x
    """
    return Asym / (1 + np.exp(K * (Infl - x))) ** (1 / M) + RAsym

    
def predict_inflow(
    df_new_admissions: pd.DataFrame,
    number_of_days: int,
    scenarios: Literal["log", "flat", "exp", "peak"],
    datetime_pred: pd.Timestamp,
    exclude_until: pd.Timestamp = pd.to_datetime("2000-01-01"),
) -> pd.DataFrame:
    """
    Predicts daily patient inflow using multiple scenarios (log / flat / exponential / peak) and the 5-parameter
    Richards curve.

    Input:
    - df_new_admissions     : Historical new admissions with at least "date" (datetime64) and "number" (count of new admissions)
    - number_of_days        : Number of days to forecast beyond last observed date
    - scenarios             : String indicating which scenario to use; "log", "flat", "exp" or "peak"
    - datetime_pred         : Prediction reference date
    - exclude_until         : Optional, exclude data before this date for curve fitting (default: 2000-01-01)

    Output:
    - DataFrame containing
        - "date"            : Dates for observed + predicted inflow
        - "obs"             : Fitted cumulative values (Richards curve)
        - "log"             : Daily inflow predicted from log scenario (Richards curve)
        - "flat"            : Daily inflow predicted from flat scenario
        - "exp"             : Daily inflow predicted from exponential growth scenario
        - "peak"            : Daily inflow predicted from peak growth scenario (derived from log scenario)
        (columns not relevant to a scenario will contain NaN)
    """
    # Ensure "peak" scenario always uses a logarithmic fit
    if "peak" in scenarios and "log" not in scenarios:
        scenarios = scenarios + "_log"

    # Extend prediction horizon beyond last observed date
    number_of_days = max(0, (datetime_pred - df_new_admissions["date"].max()).days) + number_of_days

    # Add helper columns
    df_new_admissions = mutate_df_new_admissions(df_new_admissions)

    # Construct new date range for prediction
    date_new = [df_new_admissions["date"].max() + datetime.timedelta(days=i) for i in range(1, number_of_days + 1)]
    new_admissions = pd.DataFrame({"date": df_new_admissions["date"].tolist() + date_new})

    # Richards/log scenario
    if any(s in scenarios for s in ["log", "log_upr", "log_lwr", "peak"]):
        df_new_admissions_RC = df_new_admissions[df_new_admissions["date"] >= exclude_until].copy()
        df_new_admissions_RC["cumulative_number"] = df_new_admissions_RC["number"].cumsum()
        try:
            popt, _ = sp.optimize.curve_fit(richards_curve_5, df_new_admissions_RC["num"], df_new_admissions_RC["cumulative_number"], maxfev=10000)

            # Cumulative predicted values
            new_admissions["obs"] = richards_curve_5(np.arange(1, len(new_admissions) + 1), *popt)

            # Daily inflow (difference)
            new_admissions["log"] = new_admissions["obs"].diff()
            new_admissions["log"].fillna(0, inplace=True)

        except Exception:
            new_admissions["obs"] = np.nan  # Fallback if curve fit fails
    
    # Flat scenario: average of last 7 days
    if "flat" in scenarios:
        recent_values = df_new_admissions["number"].dropna().tail(7)
        average = recent_values.mean() if not recent_values.empty else 0
        new_admissions["flat"] = [np.nan] * (len(new_admissions) - number_of_days) + [average] * number_of_days

    # Exponential scenario: geometric growth based on recent 7-day mean
    if "exp" in scenarios:
        recent_values = df_new_admissions["number"].dropna().tail(7)
        average = recent_values.mean() if not recent_values.empty else 0
        new_admissions["exp"] = [np.nan] * (len(new_admissions) - number_of_days) + [average * (2 ** (1 / 9)) ** i for i in range(number_of_days)]

    # Peak scenario: derived from 'log'
    if "peak" in scenarios:
        if "log" not in new_admissions.columns:
            new_admissions["peak"] = np.nan
        else:
            last_log_value = new_admissions.loc[new_admissions["date"] == df_new_admissions["date"].max(), "log"].values[0]

            log_vals = new_admissions["log"].values

            try:
                start_idx = np.where(log_vals >= last_log_value)[0][0]
            except IndexError:
                start_idx = len(df_new_admissions)

            df_subset = df_new_admissions.tail(start_idx)

            try:
                popt_peak, _ = sp.optimize.curve_fit(richards_curve_5, df_subset["num"], df_subset["number"].cumsum(), maxfev=10000)

                pred_cum = richards_curve_5(np.arange(1, len(new_admissions) + 1), *popt_peak)
                pred_peak = np.diff(pred_cum, prepend=pred_cum[0])

                pred_peak = pred_peak[-(number_of_days + 1) :]

                new_admissions["peak"] = [np.nan] * (len(new_admissions) - len(pred_peak)) + list(pred_peak)

            except Exception:
                new_admissions["peak"] = np.nan

    # Ensure all scenario columns exist (prevents KeyError downstream)
    for col in ["log", "flat", "exp", "peak"]:
        if col not in new_admissions.columns:
            new_admissions[col] = np.nan

    print("predict_inflow completed")

    return new_admissions
