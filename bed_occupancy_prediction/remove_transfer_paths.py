__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import pandas as pd


def remove_transfer_paths(Wardset: pd.DataFrame, ICUset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Removes all patient trajectories that involve transfers from another hospital.

    All patients that were transferred from another hospital at any point in their trajectory are removed entirely
    from both the ward and ICU datasets.

    Input:
    - Wardset (pd.DataFrame)              : Dataset containing ward admissions
    - ICUset (pd.DataFrame)               : Dataset containing ICU admissions

    Output:
    - tuple[pd.DataFrame, pd.DataFrame]   : Filtered ward and ICU datasets

    Note:
    - If a patient appears in either dataset with Origin == "Other hospital", all records for that patient are
      removed from both datasets.
    """
    # Name of the patient identifier column
    colname_pat_nrs = Wardset.columns[0]

    # Identify all patients that were transferred from another hospital
    transferred_patients = pd.concat(
        [Wardset.loc[Wardset["Origin"] == "Other hospital", colname_pat_nrs], ICUset.loc[ICUset["Origin"] == "Other hospital", colname_pat_nrs]]
    )

    # Remove all trajectories involving transferred patients
    Wardset_filtered = Wardset[~Wardset[colname_pat_nrs].isin(transferred_patients)]
    ICUset_filtered = ICUset[~ICUset[colname_pat_nrs].isin(transferred_patients)]

    return Wardset_filtered, ICUset_filtered
