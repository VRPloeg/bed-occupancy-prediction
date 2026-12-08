__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from datetime import timedelta
from typing import Any, Callable, Union

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from bed_occupancy_prediction.remove_transfer_paths import remove_transfer_paths
from bed_occupancy_prediction.support_functions.get_system_information import (
    cdf_df_to_fn,
    condprob_transition,
    zero_intensity_info,
)


def get_info_current_patients(
    ICUset: pd.DataFrame,
    Wardset: pd.DataFrame,
    condprobs_ICU_ward: dict[str, pd.DataFrame],
    condprobs_ward_ICU: dict[str, pd.DataFrame],
    condprobs_ICU: dict[str, pd.DataFrame],
    condprobs_ward: dict[str, pd.DataFrame],
    remove_transfers: bool = False,
) -> dict[str, Union[np.ndarray, list[dict[str, Union[str, float, dict[str, float]]]]]]:
    """
    Produces a dict containing patient information based on current ICU and ward occupancy,
    including probabilistic transition modeling and conditional lengths of stay (LoS).

    Input:
    - ICUset (pd.DataFrame)         : ICU patient data.
    - Wardset (pd.DataFrame)        : Ward patient data.
    - condprobs_ICU_ward (dict)     : Conditional probabilities for ICU to ward transitions.
    - condprobs_ward_ICU (dict)     : Conditional probabilities for ward to ICU transitions.
    - condprobs_ICU (dict)          : Survival probabilities for ICU.
    - condprobs_ward (dict)         : Survival probabilities for ward.
    - remove_transfers (bool)       : Whether to remove recent transfer paths (e.g. ICU to ward).

    Output:
    - dict containing:
        - "LoSs_ICU" (np.ndarray)   : numpy array of lengths of stay in ICU
        - "LoSs_ward" (np.ndarray)  : numpy array of lengths of stay on ward
        - "current_patient_info"    : list of dicts with keys:
            - "LOS_init"            : float, current length of stay
            - "department"          : "ICU" or "ward"
            - "prob_types"          : dict with transition probabilities for each patient type
    """
    if remove_transfers:
        Wardset, ICUset = remove_transfer_paths(Wardset, ICUset)

    # Select currently admitted patients per department
    df_ward_present = Wardset[Wardset["discharge_type"] == "Ward - still admitted"]
    df_ICU_present = ICUset[ICUset["discharge_type"] == "ICU - still admitted"]

    # Extract LoS arrays
    LoSs_ward = df_ward_present["LoS"].values
    LoSs_ICU = df_ICU_present["LoS"].values

    current_patient_info = []
    # Process ward patients
    for i in range(len(LoSs_ward)):
        pat_ward_ICU = condprob_transition(condprobs_ward_ICU["est"], condprobs_ward["est"], LoSs_ward[i])
        pat_ward_rest = 1 - pat_ward_ICU
        prob_types = {"pat_ward_ICU": pat_ward_ICU, "pat_ward_rest": pat_ward_rest}

        current_patient_info.append({"LOS_init": LoSs_ward[i], "department": "Ward", "prob_types": prob_types})

    # Process ICU patients
    for i in range(len(LoSs_ICU)):
        # Estimate probability of transition to ward
        pat_ICU_ward = condprob_transition(condprobs_ICU_ward["est"], condprobs_ICU["est"], LoSs_ICU[i])
        pat_ICU_rest = 1 - pat_ICU_ward
        prob_types = {"pat_ICU_ward": pat_ICU_ward, "pat_ICU_rest": pat_ICU_rest}
        current_patient_info.append({"LOS_init": LoSs_ICU[i], "department": "ICU", "prob_types": prob_types})

    return {"LoSs_ICU": LoSs_ICU, "LoSs_ward": LoSs_ward, "current_patient_info": current_patient_info}


def create_arrival_info(horizon: int, cumulative_arrival_intensities: Union[list[float], np.ndarray]) -> dict[str, Callable[[Union[float, np.ndarray]], float]]:
    """
    Create a pair of NHPP (Non-Homogeneous Poisson Process) intensity functions from cumulative arrival intensities 
    over a prediction horizon.

    Input:
    - horizon                   : int, number of days into the future the arrival process is defined for
    - cuml_arrival_intensities  : list or np.ndarray of cumulative intensities for each day (length horizon + 1)

    Output:
    - Dictionary with two functions:
        - "cumulative_intensity_NHPP"       : maps time (t in [0, horizon]) to cumulative intensity
        - "inv_cumulative_intensity_NHPP"   : maps cumulative intensity to time (inverse)
        
        If the cumulative intensities are all zero, returns constant zero and infinite functions.
    """
    if np.sum(cumulative_arrival_intensities) == 0:
        return zero_intensity_info()

    x = np.arange(0, horizon + 1)
    y = np.array(cumulative_arrival_intensities)

    # Linear interpolation, allowing extrapolation
    cumulative_intensity_NHPP = interp1d(x, y, kind="linear", fill_value="extrapolate", bounds_error=False)
    inv_cumulative_intensity_NHPP = interp1d(y, x, kind="linear", fill_value="extrapolate", bounds_error=False)

    return {"cumulative_intensity_NHPP": cumulative_intensity_NHPP, "inv_cumulative_intensity_NHPP": inv_cumulative_intensity_NHPP}


def get_arrival_rates(
    preds_admissions_ICU: pd.DataFrame,
    preds_admissions_ward: pd.DataFrame,
    departure_info: dict[str, Any],
) -> dict[str, dict[str, Callable[[Union[float, np.ndarray]], float]]]:
    """
    Extracts arrival intensity functions (NHPP) per scenario and patient pathway from forecasted daily admissions
    and transition probabilities.

    Input:
    - preds_admissions_ICU  : DataFrame with daily predicted ICU admissions per scenario (columns), plus a "date" column.
    - preds_admissions_ward : DataFrame with daily predicted ward admissions per scenario (columns), plus a "date" column.
    - departure_info        : Dictionary with keys:
                            - "prob_ICU_ward": probability ICU patient transfers to ward
                            - "prob_ward_ICU": probability ward patient transfers to ICU

    Output:
    - Nested dictionary: scenario → patient path (e.g. "ward_ICU") → NHPP intensity function dict:
        - "cumulative_intensity_NHPP"       : λ(t) = cumulative intensity
        - "inv_cumulative_intensity_NHPP"   : Λ⁻¹(x) = time t for given cumulative intensity x
    """
    prob_ICU_ward = departure_info["prob_ICU_ward"]
    prob_ward_ICU = departure_info["prob_ward_ICU"]

    scenarios = preds_admissions_ward.columns.drop("date")
    horizon = len(preds_admissions_ICU)

    list_scenario_arrival_rates = {}
    for scenario in scenarios:
        # Cumulative arrival intensities per path
        cumulative_ICU = np.concatenate([[0], preds_admissions_ICU[scenario].cumsum().values])
        cumulative_ward = np.concatenate([[0], preds_admissions_ward[scenario].cumsum().values])

        # Thinning streams based transition probabilities
        cumulative_ICU_ward = cumulative_ICU * prob_ICU_ward
        cumulative_ICU_rest = cumulative_ICU * (1 - prob_ICU_ward)
        cumulative_ward_ICU = cumulative_ward * prob_ward_ICU
        cumulative_ward_rest = cumulative_ward * (1 - prob_ward_ICU)

        # Convert to NHPP info
        arrival_info = {
            "ward_ICU": create_arrival_info(horizon, cumulative_ward_ICU),
            "ward_rest": create_arrival_info(horizon, cumulative_ward_rest),
            "ICU_ward": create_arrival_info(horizon, cumulative_ICU_ward),
            "ICU_rest": create_arrival_info(horizon, cumulative_ICU_rest),
        }

        list_scenario_arrival_rates[scenario] = arrival_info
    return list_scenario_arrival_rates


def get_departure_info(
    condprobs_ICU: dict[str, pd.DataFrame],
    condprobs_ward: dict[str, pd.DataFrame],
    condprobs_ICU_ward: dict[str, pd.DataFrame],
    condprobs_ward_ICU: dict[str, pd.DataFrame],
) -> dict[str, Callable[[float | np.ndarray], float | np.ndarray]]:
    """
    Extracts and transforms conditional length-of-stay distributions into
    cumulative distribution functions (CDFs) for use in DES simulations.

    Input:
    - condprobs_ICU         : dict with "est" key containing a DataFrame of ICU LoS survival probs
    - condprobs_ward        : dict with "est" key containing a DataFrame of ward LoS survival probs
    - condprobs_ICU_ward    : dict with "est" key with ICU → ward transition CDF
    - condprobs_ward_ICU    : dict with "est" key with ward → ICU transition CDF

    Output:
    - Dictionary with transition probabilities and departure distribution functions
    """

    # LOS distribution for ICU
    departure_df_ICU = condprobs_ICU["est"][["number_days_ahead", "LoS_01"]].copy()
    departure_df_ICU.rename(columns={"number_days_ahead": "LoS", "LoS_01": "cdf"}, inplace=True)
    departure_df_ICU["cdf"] = 1 - departure_df_ICU["cdf"]
    departure_df_ICU = pd.concat([pd.DataFrame({"LoS": [0], "cdf": [0.0]}), departure_df_ICU], ignore_index=True)
    departure_df_ICU["LoS"] -= 1
    departure_info_ICU = cdf_df_to_fn(departure_df_ICU)

    # LOS distribution for ICU → ward patients
    departure_df_ICU_ward = condprobs_ICU_ward["est"][["number_days_ahead", "LoS_01"]].copy()
    departure_df_ICU_ward.rename(columns={"number_days_ahead": "LoS", "LoS_01": "cdf"}, inplace=True)
    departure_df_ICU_ward = pd.concat([pd.DataFrame({"LoS": [0], "cdf": [0.0]}), departure_df_ICU_ward], ignore_index=True)
    departure_df_ICU_ward["LoS"] -= 1
    prob_ICU_ward = departure_df_ICU_ward["cdf"].max()
    df_scaled = departure_df_ICU_ward.copy()
    df_scaled["cdf"] = df_scaled["cdf"] / prob_ICU_ward
    departure_info_ICU_ward = cdf_df_to_fn(df_scaled)

    # LOS distribution for ICU → rest
    merged_ICU = pd.merge(departure_df_ICU, departure_df_ICU_ward, on="LoS", how="outer", suffixes=("_tot", "_ICU_ward"))
    merged_ICU["cdf_tot"].fillna(method="ffill", inplace=True)
    merged_ICU["cdf_ICU_ward"].fillna(method="ffill", inplace=True)
    merged_ICU["cdf_rest"] = (merged_ICU["cdf_tot"] - merged_ICU["cdf_ICU_ward"]).clip(lower=0)
    merged_ICU["cdf_rest"] = merged_ICU["cdf_rest"] / (1 - prob_ICU_ward)
    departure_df_ICU_rest = merged_ICU[["LoS", "cdf_rest"]].rename(columns={"cdf_rest": "cdf"})
    departure_info_ICU_rest = cdf_df_to_fn(departure_df_ICU_rest)

    # LOS distribution for Ward
    departure_df_ward = condprobs_ward["est"][["number_days_ahead", "LoS_01"]].copy()
    departure_df_ward.rename(columns={"number_days_ahead": "LoS", "LoS_01": "cdf"}, inplace=True)
    departure_df_ward["cdf"] = 1 - departure_df_ward["cdf"]
    departure_df_ward = pd.concat([pd.DataFrame({"LoS": [0], "cdf": [0.0]}), departure_df_ward], ignore_index=True)
    departure_df_ward["LoS"] -= 1
    departure_info_ward = cdf_df_to_fn(departure_df_ward)

    # LOS distribution for Ward → ICU
    departure_df_ward_ICU = condprobs_ward_ICU["est"][["number_days_ahead", "LoS_01"]].copy()
    departure_df_ward_ICU.rename(columns={"number_days_ahead": "LoS", "LoS_01": "cdf"}, inplace=True)
    departure_df_ward_ICU = pd.concat([pd.DataFrame({"LoS": [0], "cdf": [0.0]}), departure_df_ward_ICU], ignore_index=True)
    departure_df_ward_ICU["LoS"] -= 1
    prob_ward_ICU = departure_df_ward_ICU["cdf"].max()
    df_scaled_ward = departure_df_ward_ICU.copy()
    df_scaled_ward["cdf"] = df_scaled_ward["cdf"] / prob_ward_ICU
    departure_info_ward_ICU = cdf_df_to_fn(df_scaled_ward)

    # LOS distribution for Ward → rest
    merged_ward = pd.merge(departure_df_ward, departure_df_ward_ICU, on="LoS", how="outer", suffixes=("_tot", "_ward_ICU"))
    merged_ward["cdf_tot"].fillna(method="ffill", inplace=True)
    merged_ward["cdf_ward_ICU"].fillna(method="ffill", inplace=True)
    merged_ward["cdf_rest"] = (merged_ward["cdf_tot"] - merged_ward["cdf_ward_ICU"]).clip(lower=0)
    merged_ward["cdf_rest"] = merged_ward["cdf_rest"] / (1 - prob_ward_ICU)
    departure_df_ward_rest = merged_ward[["LoS", "cdf_rest"]].rename(columns={"cdf_rest": "cdf"})
    departure_info_ward_rest = cdf_df_to_fn(departure_df_ward_rest)

    return {
        "prob_ward_ICU": prob_ward_ICU,
        "prob_ICU_ward": prob_ICU_ward,
        "departure_info_ICU": departure_info_ICU,
        "departure_info_ward": departure_info_ward,
        "departure_info_ICU_ward": departure_info_ICU_ward,
        "departure_info_ward_ICU": departure_info_ward_ICU,
        "departure_info_ICU_rest": departure_info_ICU_rest,
        "departure_info_ward_rest": departure_info_ward_rest,
    }


def get_patienttype_info(
    departure_info: dict[str, Callable[[float | np.ndarray], float | np.ndarray]],
) -> dict[str, dict[str, float | dict[str, float] | Callable[[float], float] | Callable[[float | np.ndarray], float | np.ndarray]]]:
    """
    Returns a dictionary with configuration data for each patient type, including departure distributions,
    transitions, and arrival rules.

    Input:
    - departure_info    : dict mapping keys like "departure_info_ward_rest" to callable dictionaries

    Output:
    - A dictionary mapping patient type identifiers to structured info
    """
        
    def constant_function(value):
        return lambda _: value

    return {
        "pat_ward_ICU": {
            "departure_dist_info": departure_info["departure_info_ward_ICU"],
            "departure_transition_info": {"ICU": constant_function(1)},
            "type_transition_info": {"pat_ICU_cfward": constant_function(1)},
            "department_arrival_info": {"Ward": 1},
            "arrival_distribution": "NHPois",
        },
        "pat_ICU_rest": {
            "departure_dist_info": departure_info["departure_info_ICU_rest"],
            "department_arrival_info": {"ICU": 1},
            "arrival_distribution": "NHPois",
        },
        "pat_ICU_ward": {
            "departure_dist_info": departure_info["departure_info_ICU_ward"],
            "departure_transition_info": {"Ward": constant_function(1)},
            "type_transition_info": {"pat_ward_cfICU": constant_function(1)},
            "department_arrival_info": {"ICU": 1},
            "arrival_distribution": "NHPois",
        },
        "pat_ward_rest": {
            "departure_dist_info": departure_info["departure_info_ward_rest"],
            "department_arrival_info": {"Ward": 1},
            "arrival_distribution": "NHPois",
        },
        "pat_ICU_cfward": {"departure_dist_info": departure_info["departure_info_ICU"]},
        "pat_ward_cfICU": {"departure_dist_info": departure_info["departure_info_ward"]},
    }


def compute_historical_occupancy(
    Wardset: pd.DataFrame,
    ICUset: pd.DataFrame,
    LoSs_ICU: np.ndarray,
    LoSs_ward: np.ndarray,
    pred_date: Union[str, pd.Timestamp],
    remove_transfers: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Compute historical daily occupancy (ward and ICU) up to the prediction date.

    Input:
    - Wardset           : DataFrame containing Ward patient data
    - ICUset            : DataFrame containing ICU patient data
    - LoSs_ICU          : Length-of-stay values for ICU patients currently in ICU
    - LoSs_ward         : Length-of-stay values for ward patients currently in the ward
    - pred_date         : Prediction reference date (end of historical window)
    - remove_transfers  : Whether to remove transfer paths before computing occupancy

    Output:
    - Dictionary with two DataFrames:
        - "hist_occupancy_ICU"  : daily historical ICU occupancy
        - "hist_occupancy_ward" : daily historical ward occupancy
    """

    if remove_transfers:
        Wardset, ICUset = remove_transfer_paths(Wardset, ICUset)

    startdate_history = pd.to_datetime(min(Wardset["startdatetime"].min(), ICUset["startdatetime"].min())).floor("D")
    enddate_history = pd.to_datetime(pred_date)

    dates_history = pd.date_range(start=startdate_history, end=enddate_history, freq="H")

    # Ward occupancy
    Wardset = Wardset.copy()
    Wardset["enddatetime"] = Wardset["enddatetime"].fillna(enddate_history + timedelta(days=1))
    occupancy_ward = [(Wardset["startdatetime"] < d) & (Wardset["enddatetime"] >= d) for d in dates_history]
    occupancy_ward_minute = np.sum(occupancy_ward, axis=1)

    # ICU occupancy
    ICUset = ICUset.copy()
    ICUset["enddatetime"] = ICUset["enddatetime"].fillna(enddate_history + timedelta(days=1))
    occupancy_ICU = [(ICUset["startdatetime"] < d) & (ICUset["enddatetime"] >= d) for d in dates_history]
    occupancy_ICU_minute = np.sum(occupancy_ICU, axis=1)

    # Summarize per day
    hist_occupancy_ward = pd.DataFrame({"date": dates_history, "occupancy": occupancy_ward_minute})
    hist_occupancy_ward["date"] = hist_occupancy_ward["date"].dt.floor("D")
    hist_occupancy_ward = hist_occupancy_ward.groupby("date").occupancy.max().reset_index()
    hist_occupancy_ward.loc[hist_occupancy_ward.index[-1], "occupancy"] = len(LoSs_ward)

    hist_occupancy_ICU = pd.DataFrame({"date": dates_history, "occupancy": occupancy_ICU_minute})
    hist_occupancy_ICU["date"] = hist_occupancy_ICU["date"].dt.floor("D")
    hist_occupancy_ICU = hist_occupancy_ICU.groupby("date").occupancy.max().reset_index()
    hist_occupancy_ICU.loc[hist_occupancy_ICU.index[-1], "occupancy"] = len(LoSs_ICU)

    return {"hist_occupancy_ICU": hist_occupancy_ICU, "hist_occupancy_ward": hist_occupancy_ward}


def get_system_information(
    Wardset: pd.DataFrame,
    ICUset: pd.DataFrame,
    preds_admissions_ICU: pd.DataFrame,
    preds_admissions_ward: pd.DataFrame,
    condprobs_ICU: dict[str, pd.DataFrame],
    condprobs_ward: dict[str, pd.DataFrame],
    condprobs_ICU_ward: dict[str, pd.DataFrame],
    condprobs_ward_ICU: dict[str, pd.DataFrame],
    pred_date: Union[str, pd.Timestamp],
    remove_transfers: bool = False,
) -> dict[str, Union[pd.DataFrame, list[dict[str, Union[float, str, dict[str, float]]]], list[float]]]:
    """
    Collects and organizes all system-level inputs needed for discrete event simulation (DES) and plotting.

    Input:
    - Wardset                           : Ward patient data
    - ICUset                            : ICU patient data
    - preds_admissions_ICU              : Dataframe containing the predicted ICU admissions
    - preds_admissions_ward             : Dataframe containing the predicted ward admissions
    - condprobs_ICU                     : Estimated LoS probabilities for ICU patients
    - condprobs_ward                    : Estimated LoS probabilities for ward patients
    - condprobs_ICU_ward                : Estimated LoS probabilities for ICU → ward transitions
    - condprobs_ward_ICU                : Estimated LoS probabilities for ward → ICU transitions
    - pred_date                         : Prediction reference date (end of historical window)
    - remove_transfers                  : If true, patients transferred from other hospitals are excluded

    Output:
    - Dictionary with:
        - "departure_info"              : Dictionary of LoS functions and transition probabilities
        - "list_scenario_arrival_rates" : Scenario-specific arrival rate info for each patient type
        - "patienttype_info"            : Metadata describing each patient type's transition logic
        - "current_patient_info"        : Combined patient records for ICU and ward
        - "current_patient_info_ward"   : Subset of ward patients
        - "current_patient_info_ICU"    : Subset of ICU patients
        - "current_LoSs_ward"           : List of current LoS values for ward patients
        - "current_LoSs_ICU"            : List of current LoS values for ICU patients
        - "hist_occupancy_ICU"          : Daily historical ICU occupancy
        - "hist_occupancy_ward"         : Daily historical ward occupancy
        """
    # Generate all departure CDFs and transition probabilities
    departure_info = get_departure_info(condprobs_ICU, condprobs_ward, condprobs_ICU_ward, condprobs_ward_ICU)

    # Convert cumulative arrival intensities into scenario-specific NHPP inputs
    list_scenario_arrival_rates = get_arrival_rates(preds_admissions_ICU, preds_admissions_ward, departure_info)

    # Define each patient type's movement logic (e.g. ICU → ward)
    patienttype_info = get_patienttype_info(departure_info)

    # Analyze patients still present on pred_date
    current_patient_data = get_info_current_patients(ICUset, Wardset, condprobs_ICU_ward, condprobs_ward_ICU, condprobs_ICU, condprobs_ward, remove_transfers)
    current_patient_info = current_patient_data["current_patient_info"]
    current_patient_info_ward = [current_patient for current_patient in current_patient_info if current_patient["department"] == "Ward"]
    current_patient_info_ICU = [current_patient for current_patient in current_patient_info if current_patient["department"] == "ICU"]

    # Reconstruct historical occupancy curve up to pred_date
    hist_occupancy_data = compute_historical_occupancy(
        Wardset,
        ICUset,
        LoSs_ICU=current_patient_data["LoSs_ICU"],
        LoSs_ward=current_patient_data["LoSs_ward"],
        pred_date=pred_date,
        remove_transfers=remove_transfers,
    )

    print("get_system_information completed")

    return {
        "departure_info": departure_info,
        "list_scenario_arrival_rates": list_scenario_arrival_rates,
        "patienttype_info": patienttype_info,
        "current_patient_info": current_patient_info,
        "current_patient_info_ward": current_patient_info_ward,
        "current_patient_info_ICU": current_patient_info_ICU,
        "current_LoSs_ward": [list(d.values())[0] for d in current_patient_info_ward],
        "current_LoSs_ICU": [list(d.values())[0] for d in current_patient_info_ICU],
        "hist_occupancy_ICU": hist_occupancy_data["hist_occupancy_ICU"],
        "hist_occupancy_ward": hist_occupancy_data["hist_occupancy_ward"],
    }
