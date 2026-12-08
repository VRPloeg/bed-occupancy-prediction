__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import pandas as pd
from lifelines import KaplanMeierFitter

from bed_occupancy_prediction.support_functions.condprobs import (
    est_condprobs,
    est_condprobs_flow,
    get_survival_params,
)


def fit_kaplan_meier(data: pd.DataFrame) -> KaplanMeierFitter:
    """
    Fits a Kaplan-Meier survival curve to Length of Stay data.

    Input:
    - data     : DataFrame containing columns "LoS" and "event"

    Output:
    - Fitted Kaplan-Meier model
    """
    kmf = KaplanMeierFitter()
    kmf.fit(durations=data["LoS"], event_observed=data["event"])
    return kmf


def survival_analysis(ICUset: pd.DataFrame, Wardset: pd.DataFrame) -> dict:
    """
    Performs survival analysis for ward and ICU populations and estimates conditional probabilities of discharge
    and inter-department transfers.

    Input:
    - ICUset     : DataFrame containing ICU admissions
    - Wardset    : DataFrame containing ward admissions

    Output:
    - Dictionary containing fitted KM models and conditional probability matrices
    """
    # Discharge type labels
    value_discharge_ward_ICU = "Ward - transfer to ICU"
    value_discharge_ICU_ward = "ICU - transfer to ward"
    value_discharge_ward_other = "Ward - other hospital"

    # Mark transfer events
    df_ICU_ward = ICUset.copy()
    df_ward_ICU = Wardset.copy()

    df_ICU_ward["event"] = df_ICU_ward["discharge_type"] == value_discharge_ICU_ward
    df_ward_ICU["event"] = df_ward_ICU["discharge_type"] == value_discharge_ward_ICU

    # Only include transferred patients for KM fitting
    if (df_ward_ICU["event"] == 1).any():
        df_ward_ICU = df_ward_ICU[df_ward_ICU["event"] == 1]
    if (df_ICU_ward["event"] == 1).any():
        df_ICU_ward = df_ICU_ward[df_ICU_ward["event"] == 1]

    # Data without transfers to other hospitals
    df_ward_no_transfer = Wardset[Wardset["discharge_type"] != value_discharge_ward_other]

    # Transfer percentages
    perc_ICU_ward = (df_ICU_ward["event"] == 1).sum() / len(ICUset) if len(ICUset) > 0 else 0
    perc_ward_ICU = (df_ward_ICU["event"] == 1).sum() / len(df_ward_no_transfer) if len(df_ward_no_transfer) > 0 else 0

    # KM-fits
    fit_ward = fit_kaplan_meier(Wardset)
    fit_ICU = fit_kaplan_meier(ICUset)
    fit_ward_ICU = fit_kaplan_meier(df_ward_ICU)
    fit_ICU_ward = fit_kaplan_meier(df_ICU_ward)

    # Maximum LoSs
    max_LoS_ward = len(get_survival_params(fit_ward))
    max_LoS_ICU = len(get_survival_params(fit_ICU))
    max_LoS_ward_ICU = len(get_survival_params(fit_ward_ICU))
    max_LoS_ICU_ward = len(get_survival_params(fit_ICU_ward))

    # Conditional probabilities
    condprobs_ward = est_condprobs(fit_ward, max_LoS=max_LoS_ward)
    condprobs_ICU = est_condprobs(fit_ICU, max_LoS=max_LoS_ICU)

    condprobs_ward_ICU = est_condprobs_flow(fit_ward_ICU, fit_ward, perc=perc_ward_ICU, max_LoS=max_LoS_ward_ICU)
    condprobs_ICU_ward = est_condprobs_flow(fit_ICU_ward, fit_ICU, perc=perc_ICU_ward, max_LoS=max_LoS_ICU_ward)

    print("survival_analysis completed")

    return {
        "fit_ward": fit_ward,
        "fit_ICU": fit_ICU,
        "fit_ward_ICU": fit_ward_ICU,
        "fit_ICU_ward": fit_ICU_ward,
        "condprobs_ward": condprobs_ward,
        "condprobs_ICU": condprobs_ICU,
        "condprobs_ward_ICU": condprobs_ward_ICU,
        "condprobs_ICU_ward": condprobs_ICU_ward,
    }
