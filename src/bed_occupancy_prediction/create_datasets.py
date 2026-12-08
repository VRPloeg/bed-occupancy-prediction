__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import warnings
from typing import Literal, Tuple, Union

import numpy as np
import pandas as pd

from bed_occupancy_prediction.standardize_data import standardize_data

warnings.filterwarnings("ignore")

"""
The input of this code is a CSV-file with patient mutation data from the EHR, in either English or Dutch, structured 
as specified in "required_data.txt". In addition, this code takes a language indicator specifying the input file 
language as input:
- "EN"      : English
- "NL"      : Dutch

The code uses this CSV-file to create the following output:
- ICUset                : Dataframe containing patient mutation data for ICU admissions and discharges
- Wardset               : Dataframe containing patient mutation data for ward admissions and discharges
- df_new_admissions     : Dataframe containing counts of new admissions to ICU and ward, including cumulative totals
- datetime_pred         : The most recent moment in time in the CSV-inputfile
"""


def load_data(csv_data: str, language: Literal["EN", "NL"]) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """
    Load and standardize patient mutation data, calculate length of stay (LoS), and return latest timestamp.

    Input:
    - csv_data        : Path to input CSV-file
    - language        : Language indicator ("EN" or "NL")

    Output:
    - data            : Standardized DataFrame
    - datetime_pred   : Latest admission timestamp
    """
    # Reading in the input, the CSV file
    data = standardize_data(csv_data, language)

    # Computing LoS, creating columns "startdate" and "enddate" for grouping results later and determining datetime_pred
    data["startdatetime"] = pd.to_datetime(data["startdatetime"])  # Convert to correct type to be able to compute difference
    data["enddatetime"] = pd.to_datetime(data["enddatetime"])  # idem
    data["startdate"] = data["startdatetime"].dt.date
    data["enddate"] = data["enddatetime"].dt.date
    data["LoS"] = (data["enddatetime"] - data["startdatetime"]).dt.days + 1

    datetime_pred = max(data["enddatetime"])

    return data, datetime_pred


def process_icu_data(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process ICU-related data to define discharge and admittance types.

    Input:
    - data         : Standardized input DataFrame

    Output:
    - ICUset       : DataFrame of ICU admissions
    - arrival_ICU  : DataFrame containing daily counts of direct ICU admissions
    """
    # Creating ICUset by selecting admittances to ICU
    ICUset = data.loc[data["ICU admittance"]]

    # Initializing the "discharge_type" column with None (i.e. NA in pandas)
    ICUset["discharge_type"] = None

    # Determining all possible values of "Destination"
    possible_destinations = ICUset["Destination"].unique()

    # Determining the specific value of "Destination" that is associated with each mutation per patient and creating
    # general column with destinations
    destinations_deceased = [x for x in possible_destinations if pd.notnull(x) and "Deceased" in x]
    destinations_facilities = [x for x in possible_destinations if pd.notnull(x) and ("facility" in x or "Hospice" in x)]

    ICUset.loc[ICUset["Destination"].isin(destinations_deceased), "discharge_type"] = "ICU - deceased"
    ICUset.loc[ICUset["Destination"].isin(destinations_facilities), "discharge_type"] = "ICU - other facility"
    ICUset.loc[ICUset["Destination"] == "Own living environment", "discharge_type"] = "ICU - home"
    ICUset.loc[ICUset["Destination"] == "Ward", "discharge_type"] = "ICU - transfer to ward"
    ICUset.loc[ICUset["Destination"] == "Still in ICU", "discharge_type"] = "ICU - still admitted"
    ICUset.loc[ICUset["Destination"] == "Other hospital", "discharge_type"] = "ICU - other hospital"

    # Empty values (NAs) in the "discharge_type" column are filled with the value "ICU - other"
    ICUset["discharge_type"].fillna("ICU - other", inplace=True)

    # Determining the "event" variable for the survival analysis
    ICUset["event"] = ICUset["discharge_type"].apply(lambda x: 0 if x in ["ICU - other hospital", "ICU - still admitted"] else 1)

    # Creating an "admittance_type" column which indicates whether a patient arrived directly or indirectly to the ICU
    ICUset["admittance_type"] = ICUset["Origin"].apply(lambda x: "indirect" if x in ["Ward", "Own hospital", "Other hospital"] else "direct")

    # Determining which arrivals to the ICU are "direct", i.e. not from other hospitals or departments
    arrival_ICU = (
        ICUset[ICUset["admittance_type"] == "direct"].groupby(["startdate"]).size().reset_index(name="number_icu").rename(columns={"startdate": "date"})
    )

    return ICUset, arrival_ICU


"""
Creating Wardset and basic analysis on 'Origin' and 'Destination' information
"""


def process_ward_data(data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process ward-related data to define discharge and admittance types.

    Input:
    - data         : Standardized input DataFrame

    Output:
    - Wardset      : DataFrame of ward admissions
    - arrival_ward : DataFrame containing daily counts of direct ward admissions
    """
    # Creating Wardset
    Wardset = data.loc[~data["ICU admittance"]]

    # Initializing the "discharge_type" column with None (i.e. NA in pandas)
    Wardset["discharge_type"] = None

    # Determining all possible values of "Destination"
    possible_destinations = Wardset["Destination"].unique()

    # Determining the specific value of "Destination" that is associated with each mutation per patient and creating
    # general column with destinations
    destinations_deceased = [x for x in possible_destinations if pd.notnull(x) and "Deceased" in x]
    destinations_facilities = [x for x in possible_destinations if pd.notnull(x) and ("facility" in x or "Hospice" in x)]

    Wardset.loc[Wardset["Destination"].isin(destinations_deceased), "discharge_type"] = "Ward - deceased"
    Wardset.loc[Wardset["Destination"].isin(destinations_facilities), "discharge_type"] = "Ward - other facility"
    Wardset.loc[Wardset["Destination"] == "Own living environment", "discharge_type"] = "Ward - home"
    Wardset.loc[Wardset["Destination"] == "ICU", "discharge_type"] = "Ward - transfer to ICU"
    Wardset.loc[Wardset["Destination"] == "Still in Ward", "discharge_type"] = "Ward - still admitted"
    Wardset.loc[Wardset["Destination"] == "Other hospital", "discharge_type"] = "Ward - other hospital"

    # Empty values (NAs) in the "discharge_type" column are filled with the value "Ward - other"
    Wardset["discharge_type"].fillna("Ward - other", inplace=True)

    # Determining the "event" variable for the survival analysis
    Wardset["event"] = Wardset["discharge_type"].apply(lambda x: 0 if x in ["Ward - other hospital", "Ward - still admitted"] else 1)

    # Creating an "admittance_type" column which indicates whether a patient arrived directly or indirectly to the ward
    Wardset["admittance_type"] = Wardset["Origin"].apply(lambda x: "indirect" if x in ["ICU", "Own hospital", "Other hospital"] else "direct")

    # Determining which arrivals to the ward are "direct", i.e. not from other hospitals or departments
    arrival_ward = (
        Wardset[Wardset["admittance_type"] == "direct"].groupby(["startdate"]).size().reset_index(name="number_ward").rename(columns={"startdate": "date"})
    )

    return Wardset, arrival_ward


"""
Creating df_new_admittances
"""


def compute_new_admittances(
    arrival_ICU: pd.DataFrame, arrival_ward: pd.DataFrame, datetime_pred: pd.Timestamp, startdate_filter: str = "2020-03-03"
) -> pd.DataFrame:
    """
    Combine ICU and ward arrivals into a full admission timeline with daily and cumulative totals.

    Input:
    - arrival_ICU        : DataFrame of direct ICU admissions per day
    - arrival_ward       : DataFrame of direct ward admissions per day
    - datetime_pred      : Prediction datetime (latest admission datetime in the input)
    - startdate_filter   : Cut-off date to remove early noise.

    Output:
    - df_new_admittances : DataFrame with merged daily admission info
    """
    startdate_min = min([df["date"].min() for df in [arrival_ICU, arrival_ward] if not df.empty], default=None)

    df_new_admittances = pd.DataFrame({"date": pd.date_range(start=startdate_min, end=datetime_pred, freq="D")})

    # Ensure that the data in the "date" column are converted to datetime objects, in case they were not yet
    df_new_admittances["date"] = pd.to_datetime(df_new_admittances["date"])
    arrival_ICU["date"] = pd.to_datetime(arrival_ICU["date"])
    arrival_ward["date"] = pd.to_datetime(arrival_ward["date"])

    # Align "arrival_ICU" and "arrival_ward" to allow merging, and add the column "cumulative_number_icu" and "cumulative_number_ward"
    ICU_arrivals_reshape = pd.merge(df_new_admittances, arrival_ICU, on="date", how="left")
    ICU_arrivals_reshape["number_icu"].fillna(0, inplace=True)
    ICU_arrivals_reshape["cumulative_number_icu"] = ICU_arrivals_reshape["number_icu"].cumsum()
    Ward_arrivals_reshape = pd.merge(df_new_admittances, arrival_ward, on="date", how="left").drop(columns=["date"])
    Ward_arrivals_reshape["number_ward"].fillna(0, inplace=True)
    Ward_arrivals_reshape["cumulative_number_ward"] = Ward_arrivals_reshape["number_ward"].cumsum()

    # Merging DataFrames with arrival information
    df_new_admittances = pd.concat([ICU_arrivals_reshape, Ward_arrivals_reshape], axis=1)

    # Removing extremely early arrivals
    df_new_admittances = df_new_admittances[df_new_admittances["date"] >= startdate_filter]

    # Adding new columns "number" and "cumulative_number" to df_arrivals_total with the information of ICU and ward summed
    df_new_admittances["number"] = df_new_admittances["number_icu"] + df_new_admittances["number_ward"]
    df_new_admittances["cumulative_number"] = df_new_admittances["cumulative_number_icu"] + df_new_admittances["cumulative_number_ward"]

    # Adding sequence number
    df_new_admittances["num"] = np.arange(1, len(df_new_admittances) + 1)

    return df_new_admittances


def create_datasets(csv_data: str, language: Literal["EN", "NL"]) -> dict[str, Union[pd.DataFrame, pd.Timestamp]]:
    """
    Combine all the above functions to create the desired datasets.

    Input:
    - csv_data: Path to input CSV-file
    - language: Language indicator ("EN" or "NL")

    Output:
    - Dictionary containing:
        - ICUset (pd.DataFrame)
        - Wardset (pd.DataFrame)
        - df_new_admittances (pd.DataFrame)
        - datetime_pred (pd.Timestamp)
    """
    data, datetime_pred = load_data(csv_data=csv_data, language=language)
    ICUset, arrival_ICU = process_icu_data(data=data)
    Wardset, arrival_ward = process_ward_data(data=data)
    df_new_admittances = compute_new_admittances(arrival_ICU=arrival_ICU, arrival_ward=arrival_ward, datetime_pred=datetime_pred)

    print("create_datasets completed")

    return {"ICUset": ICUset, "Wardset": Wardset, "df_new_admittances": df_new_admittances, "datetime_pred": datetime_pred}
