__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from typing import Union

import pandas as pd

"""
This module standardizes patient mutation data exported from the EHR.

The input is a CSV-file structured according to the specifications in "required_data.txt". The file may be provided
in either English ("EN") or Dutch ("NL"). 

Based on the specified input language, column names and categorical values are mapped to a unified, standardized
format using a predefined configuration (CONFIG).

Supported languages:
- "EN"      : English
- "NL"      : Dutch

The output is a pandas DataFrame containing the standardized data.
"""

# Configuration specifying the mapping from the input language to the standardized column names and values
CONFIG = {
    "EN": {"values": {"ICU admittance": {"Yes": True, "No": False}}},
    "NL": {
        "columns": {
            "opname": "admission",
            "Herkomst": "Origin",
            "Bestemming": "Destination",
            "IC opname": "ICU admittance",
            "startdatumtijd": "startdatetime",
            "einddatumtijd": "enddatetime",
        },
        "values": {
            "Origin": {
                "Eigen woonomgeving": "Own living environment",
                "Van Kliniek": "Ward",
                "Van IC": "ICU",
                "Uit eigen ziekenhuis": "Own hospital",
                "Ander ziekenhuis": "Other hospital",
                "Instelling vr verpleging verz": "Nursing and care facility",
                "Instelling voor revalidatie": "Revalidation facility",
                "Overige instellingen": "Other facility",
                "GGZ instelling": "Mental health facility",
            },
            "Destination": {
                "Nog op IC": "Still in ICU",
                "Nog op Kliniek": "Still in Ward",
                "Naar huis": "Own living environment",
                "Naar IC": "ICU",
                "Naar Kliniek": "Ward",
                "Ander ziekenhuis": "Other hospital",
                "Naar instelling vr verpleging": "Nursing and care facility",
                "Naar instelling vr revalidatie": "Revalidation facility",
                "Naar GGZ instelling": "Mental health facility",
                "Naar overige instelling": "Other facility",
                "Hospice": "Hospice",
                "Overleden zonder obductie": "Deceased without autopsy",
                "Overleden met obductie": "Deceased with autopsy",
            },
            "ICU admittance": {"Ja": True, "Nee": False},
        },
    },
}


def standardize_data(csv_data: Union[str, bytes], language: str) -> pd.DataFrame:
    """
    Standardizes an EHR mutation dataset to a unified format.

    The function reads a CSV-file containing patient mutation data and maps column names and categorical values to
    a standardized schema based on the specified input language.

    Input:
    - csv_data  : Path to the CSV-file containing the data
    - language  : Language indicator for the input file, supported values are "EN" and "NL"

    Output:
    - Standardized dataframe

    Raises:
         ValueError: If the input language is not supported
    """
    if language not in CONFIG:
        raise ValueError(f"Unsupported language: {language}")

    config = CONFIG[language]
    data = pd.read_csv(csv_data, sep=";")

    # Renaming columns
    data = data.rename(columns=config.get("columns", {}))

    # Mapping values to standardized form
    for colname, mapping in config.get("values", {}).items():
        if colname in data:
            data[colname] = data[colname].map(mapping)

    return data
