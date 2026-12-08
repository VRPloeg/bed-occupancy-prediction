__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from typing import Callable, Union

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


def condprob_transition(df_cond_probs: pd.DataFrame, df_probs: pd.DataFrame, LoS: int) -> float:
    """
    Computes the conditional probability of a department transfer on a given day, conditional on a patient having
    already stayed for "LoS" days.

    Input:
    - df_cond_probs     : Conditional transition probabilities
    - df_probs          : Total survival probabilities
    - LoS               : Current length of stay of the patient (in days)

    Output:
    - Conditional probability of transition on day "LoS"
    """
    # Guard against invalid LoS
    if LoS < 1 or LoS > len(df_cond_probs):
        return 0.0

    # Use consistent column naming
    col_name = "LoS_01" if "LoS_01" in df_cond_probs.columns else df_cond_probs.columns[0]

    # Maximum (overall) transition probability
    prob_transition = float(df_cond_probs[col_name].max())

    # For day 1, return the unconditional transition probability
    if LoS == 1:
        return prob_transition

    try:
        numerator = prob_transition - float(df_cond_probs[col_name].iloc[LoS - 2])
        denominator = float(df_probs[col_name].iloc[LoS - 2])
        condprob = numerator / denominator if denominator != 0 else 0.0

    except (IndexError, KeyError, ValueError):
        condprob = 0.0

    # Numerical stability, avoid negative or NaN probabilities
    if pd.isna(condprob) or condprob < 0:
        condprob = 0.0

    return min(condprob, 1.0)


def zero_intensity_info() -> dict[str, Callable[[Union[float, np.ndarray]], float]]:
    """
    Returns arrival intensity functions corresponding to a zero-intensity Non-Homogeneous Poison Process (NHPP).

    This represents a degenerate arrival process with no arrivals at any time, used as a safe fallback when
    predicted arrival intensities are all zero.

    Output:
    Dictionary containing
        - "cumulative_intensity_NHPP"     : Function returning 0 for all t
        - "inv_cumulative_intensity_NHPP" : Inverse function returning infinity for all inputs
    """
    return {
        "cumulative_intensity_NHPP": lambda t: 0.0 if np.iterable(t) else 0.0,
        "inv_cumulative_intensity_NHPP": lambda x: float("inf") if np.iterable(x) else float("inf"),
    }


def cdf_df_to_fn(df: pd.DataFrame):
    """
    Converts a discrete cumulative distribution function (CDF), provided as a DataFrame, into continuous callable
    CDF and inverse-CDF (quantile) functions using linear interpolation.

    Input:
    - df  : DataFrame containing columns "LoS" (int) and "cdf" (float in [0,1])

    Output:
    - A function that takes a float or np.ndarray (time t) and returns interpolated CDF value(s).
    """
    x = df["LoS"].to_numpy()
    y = df["cdf"].to_numpy()

    # Ensure that the cdf is non-decreasing and clipped to [0,1]
    y = np.maximum.accumulate(y)
    y = np.clip(y, 0, 1)

    return {
        "cdf" : interp1d(x, y, kind="linear", fill_value=(y[0], y[-1]), bounds_error=False, assume_sorted=True),
        "icdf" : interp1d(y, x, kind="linear", fill_value=(x[0], x[-1]), bounds_error=False, assume_sorted=True),
    }
