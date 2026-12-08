__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import pandas as pd


def add_columns_condprobs(condprobs: pd.DataFrame, admitted: pd.DataFrame) -> pd.DataFrame:
    """
    Aligns current occupancy data with conditional probability matrices.

    Ensures that the conditional probabilities DataFrame contains columns for all Lengths of Stay (LoS) observed
    in the admitted patients dataset. If the maximum LoS in 'admitted' exceeds the available columns in 'condprobs',
    additional columns named 'LoS_XX' are appended and filled with zeros.

    This reflects the assumption that patients with a LoS beyond the fitted conditional probabilities will leave
    immediately.

    Input:
    - condprobs     : DataFrame containing conditional probabilities per LoS.
    - admitted      : DataFrame with observed numbers of currently admitted patients per LoS

    Output:
    - Updated conditional probabilities DataFrame with added zero-filled columns if needed.
    """
    max_LoS = admitted["LoS"].max()

    # Identify existing LoS columns in the conditional probability matrix
    existing_columns = [col for col in condprobs.columns if col.startswith("LoS_")]
    existing_columns_nums = [int(col.split("_")[1]) for col in existing_columns]

    # Determine which LoS columns are missing
    needed_LoS_nums = list(range(1, max_LoS + 1))
    missing = sorted(set(needed_LoS_nums) - set(existing_columns_nums))

    # Add missing LoS columns
    for LoS in missing:
        name_column = f"LoS_{LoS:02d}"
        condprobs[name_column] = 0.0

    # Enforce consistent column ordering
    columns_sorted = ["number_days_ahead"] + sorted([col for col in condprobs.columns if col.startswith("LoS_")])
    condprobs = condprobs[columns_sorted]

    return condprobs


def compute_pat_per_LoS(admitted: pd.DataFrame, condprobs: pd.DataFrame) -> pd.DataFrame:
    """
    Align current patient counts with the conditional probability matrix.

    This function reshapes the observed current occupancy ('admitted') into a single-row DataFrame whose columns
    correspond exactly to the LoS columns in the conditional probability matrix ('condprobs').

    The resulting DataFrame can be directly multiplied with the conditional probabilities to compute expected
    future flows.

        Input:
        - admitted     : DataFrame containing current occupancy by LoS
        - condprobs    : Dataframe containing conditional probability matrix with columns 'LoS_01', 'LoS_02', ...,
                         used to determine the required LoS structure

        Output:
        - Single-row DataFrame where each column corresponds to a LoS and contains the number of currently admitted
          patients with that LoS.
    """
    # Determine how many LoS columns are required
    num_cols = len([col for col in condprobs.columns if col.startswith("LoS_")])
    LoSs = list(range(1, num_cols + 1))

    # Construct complete LoS index
    df = pd.DataFrame({"LoS": LoSs})

    # Merge observed patient counts
    df = df.merge(admitted, on="LoS", how="left")
    df["number"] = df["number"].fillna(0).astype(int)

    # Convert LoS to column names
    df["name_column"] = df["LoS"].apply(lambda x: f"LoS_{x:02d}")
    pat_per_LoS = pd.DataFrame([df.set_index("name_column")["number"]]).rename_axis(index=None, columns=None)

    # Ensure all expected LoS columns are present
    expected_columns = [col for col in condprobs.columns if col.startswith("LoS_")]
    for col in expected_columns:
        if col not in pat_per_LoS.columns:
            pat_per_LoS[col] = 0

    # Enforce consistent column order
    pat_per_LoS = pat_per_LoS[sorted(pat_per_LoS.columns)]

    return pat_per_LoS
