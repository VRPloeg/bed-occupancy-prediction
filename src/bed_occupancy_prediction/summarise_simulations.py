__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from typing import Dict, List, Union

import numpy as np
import pandas as pd


def build_array(sim_values: List[np.ndarray], number_of_days: int, CI_val: float, pred_datetimes: pd.DatetimeIndex, prefix: str = "") -> pd.DataFrame:
    """
    Aggregate multiple simulation trajectories into mean and confidence intervals.
    
    This function stacks simulation outputs and computes, for each day:
    - the lower confidence bound
    - the mean value
    - the upper confidence bound

    Missing values (NaN) are ignored in all summary statistics.

    Input:
    - sim_values        : List of arrays containing simulated values (one array per trajectory)
    - number_of_days    : Prediction horizon in days
    - CI_val            : Confidence level (e.g. 0.8 for 80% CI)
    - pred_datetimes    : Dates corresponding to the prediction horizon
    - prefix            : Reserved for future column name extensions

    Output:
    - DataFrame containing the columns
        - "date"
        - "lbCI"        : Lower confidence interval bound
        - "avg"         : Mean over simulations
        - "ubCI"        : Upper confidence interval bound
    """
    pred_df = pd.DataFrame({"date": pred_datetimes})

    # Stack simulations column-wise: shape = (time, n_simulations)
    array = np.column_stack(sim_values)

    vals_lb = []
    vals_avg = []
    vals_ub = []
    for i in range(number_of_days + 1):
        val_lb = np.nanquantile(array[i], (1 - CI_val) / 2)
        val_avg = np.nanmean(array[i])
        val_ub = np.nanquantile(array[i], 1 - (1 - CI_val) / 2)
        vals_lb.append(val_lb)
        vals_avg.append(val_avg)
        vals_ub.append(val_ub)

    pred_df["lbCI"] = vals_lb
    pred_df["avg"] = vals_avg
    pred_df["ubCI"] = vals_ub

    return pred_df


def summarise_simulations(
    simresults: Dict[str, List[Union[pd.DataFrame, tuple]]],
    scenarios: List[str],
    number_of_days: int,
    pred_date: pd.Timestamp,
    CI_val: float = 0.80,
    all_hor_max: bool = False,
    names_cols: Dict[str, str] = None,
) -> dict[str, Union[pd.DataFrame, dict]]:
    """
    Summarise simulation results across multiple scenarios.

    For each scenario, this function:
    - extracts valid simulation trajectories
    - interpolates ICU and ward occupancy to a daily grid
    - computes mean and confidence intervals
    - extracts maximum occupancies per simulation

    The function supports two modes for maxima:
    - all_hor_max = False   : Only the overal maximum per simulation
    - all_hor_max = True    : Cumulative maxima over time

    Input:
    - simresults            : Dictionary mapping scenario names to lists of simulation outputs
    - scenarios             : List of scenarios to include in the summary
    - number_of_days        : Prediction horizon in days
    - CI_val                : Confidence level (e.g. 0.8 for 80% CI)
    - all_hor_max           : Whether to return cumulative maxima over time
    - names_cols            : Optional mapping for renaming scenario columns

    Output:
    - Dictionary with keys:
        - "pred_df_ICU"     : DataFrame with ICU mean and CI over time
        - "pred_df_ward"    : DataFrame with ward mean and CI over time
        - "maximums_ICU"    : Peak ICU loads per scenario
        - "maximums_ward"   : Peak ward loads per scenario
    """
    pred_datetimes = pd.date_range(start=pred_date, periods=number_of_days + 1, freq="D")

    # Containers for maxima
    maximums_ICU = {} if all_hor_max else []
    maximums_ward = {} if all_hor_max else []

    pred_df_ICU = pd.DataFrame({"date": pred_datetimes})
    pred_df_ward = pd.DataFrame({"date": pred_datetimes})

    for scenario in scenarios:
        sim_list = simresults.get(scenario, [])

        # Accept either DataFrames or tuples containing a DataFrame
        filtered_sim_list = []
        for sim in sim_list:
            if isinstance(sim, pd.DataFrame):
                filtered_sim_list.append(sim)
            elif isinstance(sim, tuple) and len(sim) > 0 and isinstance(sim[0], pd.DataFrame):
                filtered_sim_list.append(sim[0])

        if len(filtered_sim_list) == 0:
            print(f"Warning: no valid simulations found for scenario '{scenario}'. Summary columns filled with NaN.")
            for df in (pred_df_ICU, pred_df_ward):
                df["lbCI"] = np.nan
                df["avg"] = np.nan
                df["ubCI"] = np.nan

            if all_hor_max:
                maximums_ICU[scenario] = np.full((number_of_days + 1, 0), np.nan)
                maximums_ward[scenario] = np.full((number_of_days + 1, 0), np.nan)
            else:
                maximums_ICU.append([np.nan])
                maximums_ward.append([np.nan])
            continue

        # Interpolate trajectories to a fixed daily grid
        interpolated_icu = []
        interpolated_ward = []
        for df in filtered_sim_list:
            t_vals = np.arange(0, number_of_days + 1)
            icu_interp = np.interp(t_vals, np.arange(len(df["ICU"])), df["ICU"].values)
            ward_interp = np.interp(t_vals, np.arange(len(df["Ward"])), df["Ward"].values)
            interpolated_icu.append(icu_interp)
            interpolated_ward.append(ward_interp)

        # Build summary DataFrames
        pred_df_ICU = build_array(interpolated_icu, number_of_days, CI_val, pred_datetimes, prefix=f"_{scenario}")
        pred_df_ward = build_array(interpolated_ward, number_of_days, CI_val, pred_datetimes, prefix=f"_{scenario}")

        # Extract maxima
        if all_hor_max:
            maximums_ICU[scenario] = np.column_stack([np.maximum.accumulate(sim["ICU"].values) for sim in filtered_sim_list])
            maximums_ward[scenario] = np.column_stack([np.maximum.accumulate(sim["Ward"].values) for sim in filtered_sim_list])
        else:
            maximums_ICU.append([max(sim["ICU"].values) for sim in filtered_sim_list])
            maximums_ward.append([max(sim["Ward"].values) for sim in filtered_sim_list])

    # Convert maxima to DataFrames if needed
    if not all_hor_max:
        colnames = [names_cols.get(s, s) if names_cols else s for s in scenarios]
        maximums_ICU = pd.DataFrame(np.column_stack(maximums_ICU), columns=colnames)
        maximums_ward = pd.DataFrame(np.column_stack(maximums_ward), columns=colnames)

    print("summarise_simulations completed")

    return {"pred_df_ICU": pred_df_ICU, "pred_df_ward": pred_df_ward, "maximums_ICU": maximums_ICU, "maximums_ward": maximums_ward}
