__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "10-12-2026"

import json
from typing import Literal

import pandas as pd

from bed_occupancy_prediction.create_datasets import create_datasets
from bed_occupancy_prediction.get_system_information import get_system_information
from bed_occupancy_prediction.make_plots_landscape import make_plots
from bed_occupancy_prediction.perform_simulation_study import (
    perform_simulation_study,
)
from bed_occupancy_prediction.predict_current_occupancy import (
    predict_current_occupancy,
)
from bed_occupancy_prediction.predict_inflow import predict_inflow
from bed_occupancy_prediction.predict_inflow_icu_ward import (
    predict_inflow_icu_ward,
)
from bed_occupancy_prediction.remove_transfer_paths import (
    remove_transfer_paths,  # Optional external dependency for use in pred_current_occupancy
)
from bed_occupancy_prediction.summarise_simulations import summarise_simulations
from bed_occupancy_prediction.support_functions.paths import (
    PATH_INPUTS,
    PATH_OUTPUTS,
)
from bed_occupancy_prediction.survival_analysis import survival_analysis


def main(
    input_fn: str = "input_data.csv",
    scenario: Literal["log", "flat", "exp", "peak"] = "log",
    number_of_days: int = 5,
    language: Literal["NL", "EN"] = "NL",
) -> None:
    """ """

    input_fp = PATH_INPUTS / input_fn

    datasets = create_datasets(csv_data=input_fp, language=language)
    pred_date = pd.to_datetime(datasets["datetime_pred"]).normalize()

    inflow = predict_inflow(
        df_new_admissions=datasets["df_new_admittances"], number_of_days=number_of_days, scenarios=scenario, datetime_pred=datasets["datetime_pred"]
    )

    inflow_icu_ward = predict_inflow_icu_ward(
        predicted_admissions=inflow, df_new_admittances=datasets["df_new_admittances"], pred_date=pred_date, scenarios=scenario
    )

    survival_analysis_dict = survival_analysis(ICUset=datasets["ICUset"], Wardset=datasets["Wardset"])

    pred_current_occupancy = predict_current_occupancy(
        ICUset=datasets["ICUset"],
        Wardset=datasets["Wardset"],
        condprobs_ward=survival_analysis_dict["condprobs_ward"],
        condprobs_ICU=survival_analysis_dict["condprobs_ICU"],
        last_date_admission_file=pred_date,
        remove_transfers=False,
        remove_transfer_paths=remove_transfer_paths,
    )

    system_information = get_system_information(
        Wardset=datasets["Wardset"],
        ICUset=datasets["ICUset"],
        preds_admissions_ICU=inflow_icu_ward["preds_admissions_icu"],
        preds_admissions_ward=inflow_icu_ward["preds_admissions_ward"],
        condprobs_ICU=survival_analysis_dict["condprobs_ICU"],
        condprobs_ward=survival_analysis_dict["condprobs_ward"],
        condprobs_ICU_ward=survival_analysis_dict["condprobs_ICU_ward"],
        condprobs_ward_ICU=survival_analysis_dict["condprobs_ward_ICU"],
        pred_date=pred_date,
        remove_transfers=False,
    )

    simulation_results = perform_simulation_study(
        pred_date=pred_date,
        number_of_days=number_of_days,
        list_scenario_arrival_rates=system_information["list_scenario_arrival_rates"]["admissions"],
        current_patient_info=system_information["current_patient_info"],
        patienttype_info=system_information["patienttype_info"],
        scenarios=[scenario],
        print_=True,
        M=1000,
        until_convg=False,
    )

    summary_simulation = summarise_simulations(
        simresults=simulation_results,
        scenarios=[scenario],
        number_of_days=number_of_days,
        pred_date=pred_date,
        CI_val=0.80,
        all_hor_max=False,
        names_cols=None,
    )

    make_plots(
        pred_admissions=inflow,
        df_new_admittances=datasets["df_new_admittances"],
        ICUset=datasets["ICUset"],
        Wardset=datasets["Wardset"],
        predicted_current_occupancy_ICU=pred_current_occupancy["predicted_current_occupancy_ICU"],
        predicted_current_occupancy_ward=pred_current_occupancy["predicted_current_occupancy_ward"],
        scenarios=scenario,
        system_information=system_information,
        pred_date=pred_date,
        summary_simulation=summary_simulation,
    )

    hospital_output = {
        "preds_admissions_icu": inflow_icu_ward["preds_admissions_icu"].to_dict(orient="records"),
        "preds_admissions_ward": inflow_icu_ward["preds_admissions_ward"].to_dict(orient="records"),
        "pred_df_ICU": summary_simulation["pred_df_ICU"].to_dict(orient="records"),
        "pred_df_ward": summary_simulation["pred_df_ward"].to_dict(orient="records"),
    }

    with open(PATH_OUTPUTS / "hospital_output.json", "w") as f:
        json.dump(hospital_output, f, indent=2, default=str)


if __name__ == "__main__":
    main()
