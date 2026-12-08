__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import pandas as pd
from lifelines import KaplanMeierFitter

"""
This module contains functions for computing conditional probabilities based on Kaplan-Meier survival curves. 
    
The conditional probabilities describe the probability that a patient remains admitted for an additional number of
days, given the number of days already spent in care. These quantities are used to model remaining length of stay
(LoS) and transfer flows between hospital units. 
    
Outputs provded by this module:
- Conditional survival probabilities (P(T > t + k | T > t)
- Corresponding lower and upper confidence bounds (95%)
- Conditional flow probabilities (e.g. ward -> ICU), relative to total outflow
"""


def get_survival_params(kmf: KaplanMeierFitter) -> pd.DataFrame:
    """
    Extract survival probabilities, standard errors and confidence intervals from a fitted Kaplan-Meier model.

    Input:
    - kmf (KaplanMeierFitter) : A fitted Kaplan-Meier estimator.

    Output:
    - DataFrame with columns
        - "surv"              : Estimated survival probabilities
        - "lower"             : Lower 95% confidence bound
        - "upper"             : Upper 95% confidence bound
        - "std_err"           : Approximate standard error, derived from CI width
    """
    surv = kmf.survival_function_["KM_estimate"]
    ci_lower = kmf.confidence_interval_["KM_estimate_lower_0.95"].values
    ci_upper = kmf.confidence_interval_["KM_estimate_upper_0.95"].values

    # Approximate standard error assuming normality
    std_err = (ci_upper - ci_lower) / (2 * 1.96)

    return pd.DataFrame({"surv": surv, "lower": ci_lower, "upper": ci_upper, "std_err": std_err})


def names_condprobs(max_LoS: int) -> dict[str, int]:
    """
    Generate standardized column names for conditional probabilities.

    Input:
    - max_LoS               : Maximum number of days ahead

    Output:
    - Dict of column names condprob_01, condprob_02, up to condprob_<max_LoS-1>
    """
    LoSs = list(range(1, max_LoS + 2))
    variable_names = [f"condprob_{str(i).zfill(2)}" for i in LoSs]
    return dict(zip(variable_names, LoSs))


def compute_condprobs(surv_probs: pd.Series, LoS: int) -> pd.Series:
    """
    Compute conditional survival probabilities k days ahead.

    Computes: P(T > t + LoS | T > t) = S(t + LoS) / S(t)

    Input:
    - surv_probs (pd.Series)  : Survival probabilities indexed by time
    - LoS (int)               : Number of days to look forward

    Output:
    - pd.Series               : Conditional probabilities P(T > t + LoS | T > t), i.e.,
                                the probability of surviving at least 'LoS' more days
                                given survival until time t.
                                Values beyond observed data range are set to 0.
    """
    return surv_probs.shift(-LoS, fill_value=0) / surv_probs


def compute_condprobs_days_ahead(surv_probs: pd.Series, max_LoS: int) -> pd.DataFrame:
    """
    Compute conditional survival probabilities for all horizons up to max_LoS.

    Input:
    - surv_probs (pd.Series)      : Survival probabilities indexed by time
    - max_LoS (int)               : Maximum number of days to look forward

    Output:
    - df_condprobs (pd.DataFrame) : Dataframe with columns condprob_01 up to and including condprob_[max_LoS].
                                    The nth row contains the probability of "surviving" k more days (condprob_k)
                                    after a stay of n days.
    """
    df_condprobs = pd.DataFrame({f"condprob_{d:02d}": compute_condprobs(surv_probs, d) for d in range(1, max_LoS + 1)})
    df_condprobs["time"] = range(2, max_LoS + 2)
    return df_condprobs


def transpose_condprobs(df: pd.DataFrame, surv_probs: pd.Series) -> pd.DataFrame:
    """
    Transposes a dataframe containing conditional survival probabilities as outputted by
    compute_condprobs_days_ahead.

    Rows correspond to the number of days ahead. Columns correspond to the number of days already admitted (LoS).
    In addition, the unconditional probabilities are added as a first column "LoS_01"

    Input:
    - df (pd.DataFrame)         : Output of compute_condprobs_days_ahead
    - surv_probs (pd.Series)    : Unconditional survival probabilities indexed by time

    Output
    - df_wide (pd.DataFrame)    : Dataframe containing conditional survival probabilities. Structured as
                                    - Rows indicate the number of days ahead being considered
                                    - Columns indicate the number of days already admitted in care
    """
    # Long format
    df_long = df.melt(id_vars="time", var_name="number_days_ahead")

    # Format LoS column names
    df_long["time"] = df_long["time"].apply(lambda x: f"LoS_{str(x).zfill(2)}")

    # Wide format
    df_wide = df_long.pivot(index="number_days_ahead", columns="time", values="value").reset_index()

    # Add unconditional survival probabilities as LoS_01
    df_wide.insert(1, "LoS_01", surv_probs.values[: len(df_wide)])

    # Reset index
    df_wide["number_days_ahead"] = range(1, len(df_wide) + 1)

    return df_wide


def confint_condprobs(condprobs: pd.DataFrame, direction: str, df_surv: pd.DataFrame) -> pd.DataFrame:
    """
    Compute confidence intervals for conditional probabilities.

    Input:
    - condprobs     : DataFrame with conditional probabilities
    - direction     : 'lwr' or 'upr', indicating whether lower or upper confidence bound should be computed
    - df_surv       : Output of get_survival_params

    Output:
    - DataFrame with adjusted conditional probabilities
    """
    # Fix Z-value for desired confidence interval
    # z_value of 1.96 corresponds to 95% confidence level, other examples: 1.645 for 90% and 2.576 for 99%
    z_value = -1.96 if direction == "lwr" else 1.96

    unconditional_bounds = df_surv["lower"] if direction == "lwr" else df_surv["upper"]

    mod = condprobs.copy()

    # Apply confidence interval adjustment to each relevant column
    for col in mod.columns:
        if col != "number_days_ahead":
            std_errors = df_surv["std_err"].values[: len(mod)]
            mod[col] = mod[col].values + z_value * std_errors
            mod[col] = mod[col].clip(lower=0, upper=1)

    # Replace unconditional column
    mod["LoS_01"] = unconditional_bounds.values[: len(mod)]

    return mod


def est_condprobs(fit: KaplanMeierFitter, max_LoS: int) -> dict[str, pd.DataFrame]:
    """
    Estimate conditional probabilities and confidence bounds.

    Input:
    - fit (KaplanMeierFitter)   : Kaplan-Meier fit
    - max_LoS                   : Maximum number of days ahead

    Output:
    - Dictionary with keys:
        - "est"                 : point estimates
        - "lwr"                 : lower confidence bounds
        - "upr"                 : upper confidence bounds
    """
    df_surv_filled = get_survival_params(fit)

    condprobs_days_ahead = compute_condprobs_days_ahead(df_surv_filled["surv"], max_LoS)
    condprobs = transpose_condprobs(condprobs_days_ahead, df_surv_filled["surv"]).fillna(0)

    condprobs_lwr = confint_condprobs(condprobs, "lwr", df_surv_filled)
    condprobs_upr = confint_condprobs(condprobs, "upr", df_surv_filled)

    return {"est": condprobs, "lwr": condprobs_lwr, "upr": condprobs_upr}


def est_condprobs_flow(fit: KaplanMeierFitter, fit_tot: KaplanMeierFitter, perc: float, max_LoS: int) -> dict[str, pd.DataFrame]:
    """
    Estimate conditional flow probabilities relative to total outflow.

    This function computes conditional probabilities of a specific patient flow (e.g. ward -> ICU) given that a
    patient leaves the origin ward, conditional on the number of days already spent in care.

    Input:
    - fit (KaplanMeierFitter)   : Kaplan-Meier fit for the specific flow
    - fit_tot                   : Kaplan-Meier fit for the total outflow from the origin ward
    - perc                      : Overal fraction of patients expected to experience this specific flow
    - max_LoS                   : Maximum number of days ahead for which conditional probabilities are computed

    Output:
    - Dictionary with keys:
        - "est"                 : Conditional flow probability point estimates
        - "lwr"                 : Lower 95% confidence bounds
        - "upr"                 : Upper 95% confidence bounds
    """
    surv_flow = get_survival_params(fit)
    surv_tot = get_survival_params(fit_tot)

    # Transform survival probabilities into cumulative flow probabilities
    df_surv_filled = surv_flow.copy()
    df_surv_filled["surv"] = perc - perc * df_surv_filled["surv"]
    df_surv_filled["lower"] = perc - perc * df_surv_filled["lower"]
    df_surv_filled["upper"] = perc - perc * df_surv_filled["upper"]

    # Probability of not yet having flowed
    prop_over = 1 - df_surv_filled["surv"]

    # Conditional probabilities k days ahead
    out = pd.DataFrame({f"condprob_{d:02d}": 1 - prop_over.shift(-d, fill_value=1 - perc) / prop_over for d in range(1, max_LoS + 1)})
    out["time"] = range(2, max_LoS + 2)

    condprobs = transpose_condprobs(out, df_surv_filled["surv"])

    # Duplicate last row of df_surv_filled
    df_surv_filled = pd.concat([df_surv_filled, df_surv_filled.tail(1)], ignore_index=True)

    # Recursive filling of conditional probabilities per LoS column
    for i in range(1, condprobs.shape[1] - 1):
        condprobs_trans = (condprobs["LoS_01"].iloc[i:] - condprobs["LoS_01"].iloc[i - 1]) / surv_tot["surv"].iloc[i - 1]

        n = len(condprobs_trans)
        if n > 0:
            condprobs.iloc[:n, i + 1] = condprobs_trans.values
            if n < len(condprobs):
                condprobs.iloc[n:, i + 1] = condprobs_trans.values[-1]
            else:
                condprobs.iloc[:, i + 1] = 0

    # Confidence intervals
    cond_lwr = confint_condprobs(condprobs, "lwr", df_surv_filled)
    cond_upr = confint_condprobs(condprobs, "upr", df_surv_filled)

    return {"est": condprobs, "lwr": cond_lwr, "upr": cond_upr}
