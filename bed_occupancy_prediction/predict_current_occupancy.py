__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from datetime import timedelta
from typing import Callable, Dict, Optional, Tuple

import pandas as pd

from bed_occupancy_prediction.support_functions.current_occupancy import (
    add_columns_condprobs,
    compute_pat_per_LoS,
)


def get_admitted_patients(df: pd.DataFrame, status_column_value: str) -> pd.DataFrame:
    """
    Select patients who are still admitted and aggregate them by current length of stay (LoS).

    This function filters the patient dataset on a specific discharge status and groups the remaining patients by
    their current LoS, yielding the number of patients at each LoS value.

    Input:
    - df                    : Dataframe containing patient-level data
    - status_column_value   : Value of the "discharge_type" column indicating that a patient is still admitted.

    Output:
    - Dataframe containing info on the still admitted patients
    """
    return df[df["discharge_type"] == status_column_value].groupby("LoS").size().reset_index(name="number")


def compute_occupancy(condprobs: pd.DataFrame, admitted_df: pd.DataFrame, last_date: pd.Timestamp) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes the expected future occupancy contributed by currently admitted patients.

    For each patient currently admitted, this function estimates the conditional probability of still being
    admitted after n days ahead, given the current length of stay (LoS). These conditional survival probabilities
    are multiplied by the number of patients per LoS to obtain expected occupancy trajectories over time.

    Input:
    - condprobs          : Dataframe containing conditional probabilities of remaining admitted indexed by current LoS and days ahead
    - admitted_df        : Output of "get_admitted_patients"
    - last_date          : pd.Timestamp corresponding to the current occupancy (t = 0)

    Output:
    - occupancy          : DataFrame containing expected occupancy over time
    - pat_per_LoS        : DataFrame containing distribution of currently admitted patients by LoS, used internally for occupancy calculation and returned for diagnostic and plotting purposes.
    """
    # Augment conditional probabilities with patient counts
    condprobs = add_columns_condprobs(condprobs, admitted_df)
    pat_per_LoS = compute_pat_per_LoS(admitted_df, condprobs)

    # Remove time index and compute expected contributions
    est = condprobs.drop(columns="number_days_ahead")
    df_product = est.multiply(pat_per_LoS.values, axis=1)

    # Aggregate expected occupancy
    occupancy = pd.concat([pat_per_LoS, df_product], ignore_index=True).fillna(0)
    occupancy["sum"] = occupancy.sum(axis=1)

    # Construct calendar dates
    occupancy["date"] = [last_date + timedelta(days=i) for i in range(occupancy.shape[0])]

    occupancy = occupancy[["date", "sum"] + [col for col in occupancy.columns if col not in ["date", "sum"]]]

    return occupancy, pat_per_LoS


def predict_current_occupancy(
    ICUset: pd.DataFrame,
    Wardset: pd.DataFrame,
    condprobs_ward: Dict[str, pd.DataFrame],
    condprobs_ICU: Dict[str, pd.DataFrame],
    last_date_admission_file: pd.Timestamp,
    remove_transfers: bool = False,
    remove_transfer_paths: Optional[Callable] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Predicts current and future occupancy of ward and ICU beds based on conditional probabilities and
    current patients' length of stay.

    Optionally, patients transferred from other hospitals can be excluded prior to analysis.

    Input:
    - ICUset                    : Dataset containing ICU patient information
    - Wardset                   : Dataset containing ward patient information
    - condprobs_ward            : Dictionary containing ward conditional probabilities, must include key "est" mapping to a DataFrame of conditional survival probabilities
    - condprobs_ICU             : Dictionary containing ICU conditional probabilities, must include key "est" mapping to a DataFrame of conditional survival probabilities
    - last_date_admission_file  : Last date observed in the admission dataset
    - remove_transfers          : Optional bool. If True, patients transferred from other hospitals are removed before computing occupancy
    - remove_transfer_paths     : Optional function that removes transfer paths from the ward and ICU datasets. Only used if "remove_transfers = True".

    Output:
    - Dictionary with the following entries:
      - "predicted_current_occupancy_ICU"   : pd.DataFrame
      - "predicted_current_occupancy_ward"  : pd.DataFrame
      - "pat_per_LoS_ICU"                   : pd.DataFrame
      - "pat_per_LoS_ward"                  : pd.DataFrame
    """
    if remove_transfers and remove_transfer_paths is not None:
        Wardset, ICUset = remove_transfer_paths(Wardset, ICUset)

    # Select patients still admitted
    admitted_ward = get_admitted_patients(Wardset, "Ward - still admitted")
    admitted_ICU = get_admitted_patients(ICUset, "ICU - still admitted")

    # Compute expected occupancy trajectories
    occupancy_ward, pat_per_LoS_ward = compute_occupancy(condprobs_ward["est"], admitted_ward, last_date_admission_file)
    occupancy_ICU, pat_per_LoS_ICU = compute_occupancy(condprobs_ICU["est"], admitted_ICU, last_date_admission_file)

    print("predict_current_occupancy completed")

    return {
        "predicted_current_occupancy_ICU": occupancy_ICU,
        "predicted_current_occupancy_ward": occupancy_ward,
        "pat_per_LoS_ICU": pat_per_LoS_ICU,
        "pat_per_LoS_ward": pat_per_LoS_ward,
    }
