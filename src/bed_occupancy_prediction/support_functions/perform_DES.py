__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from typing import Callable

import numpy as np


def rnhpois(t: float, cumulative_intensity: Callable[[float], float], inv_cumulative_intensity: Callable[[float], float]) -> float:
    """
    Samples the next arrival time from a Non-Homogeneous Poison Process (NHPP) using inversion of the cumulative
    intensity function.

    Input:
    - t                         : Current time
    - cumulative_intensity      : Cumulative intensity function Lambda(t)
    - inv_cumulative_intensity  : inverse of cumulative intensity

    Output:
    - Time of next arrival, or np.inf if no arrival occurs
    """
    ttime = np.random.exponential(1.0) + cumulative_intensity(t)

    if ttime > cumulative_intensity(np.inf):
        return np.inf
    else:
        return inv_cumulative_intensity(ttime)


def sample_remaining_LoS(
    current_los: float, departure_cdf: Callable[[float | np.ndarray], float | np.ndarray], departure_icdf: Callable[[float | np.ndarray], float | np.ndarray]
) -> float:
    """
    Samples the remaining Length of Stay (LoS) for a patient, conditional on having already stayed "current_los" days.

    Implements inverse transform sampling from the conditional distribution P(T > t | T > current_los), where
    T denotes the total LoS.

    Input:
    - current_los       : Current LoS in days
    - departure_cdf     : CDF of the departure time distribution
    - departure_icdf    : Inverse CDF (quantile function) of the departure time distribution

    Output:
    - Sampled remaining LoS in days, floored at one minute
    """
    eps = 1 / (24 * 60)  # one minute in days

    # Conditional CDF evaluated at current LoS
    cdf_val = departure_cdf(current_los - 2)

    u = np.random.uniform()

    # Conditional quantile
    quantile = u * (1 - cdf_val) + cdf_val
    sampled_los = departure_icdf(quantile) - current_los + 2

    return max(eps, float(sampled_los))
