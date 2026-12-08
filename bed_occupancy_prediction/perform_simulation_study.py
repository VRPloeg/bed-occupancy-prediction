__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from multiprocessing import cpu_count
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.utils import resample

from bed_occupancy_prediction.perform_DES import perform_DES
from bed_occupancy_prediction.support_functions.perform_simulation_study import (
    constantfn,
)


def bootstrap_stat(vec: np.ndarray, stat_fn: Callable[[np.ndarray], float], B: int = 1000) -> np.ndarray:
    """
    Computes a bootstrap distribution of a statistic.

    Input:
    - vec       : Input vector to bootstrap from
    - stat_fn   : Statistic to compute on each bootstrap sample
    - B         : Number of bootstrap samples, by default 1000

    Output:
    - Array of length B containing bootstrap estimates of the statistic
    """
    return np.array([stat_fn(resample(vec)) for _ in range(B)])


def perform_simulation_study(
    pred_date: pd.Timestamp,
    number_of_days: int,
    list_scenario_arrival_rates: Dict[str, dict],
    current_patient_info: List[dict],
    patienttype_info: pd.DataFrame,
    scenarios: List[str],
    print_: bool = True,
    M: int = 1000,
    until_convg: bool = False,
) -> Dict[str, List[Any]]:
    """
    Perform a simulation study for multiple arrival-rate scenarios using repeated discrete-event simulations (DES).

    For each scenario, a large number of independent DES runs are executed in parallel. Optionally, simulations are
    repeated until convergence criteria based on bootstrap confidence are met.

    Time is measured in days, and simulation output is aggregated to daily occupancy counts.

    Input:
    - pred_date                     : pd.Timestamp
    - number_of_days                : Simulation horizon in days
    - list_scenario_arrival_rates   : Dictionary mapping scenario labels to arrival-rate configurations
    - current_patient_info          : Information on patients present in the system at t = 0
    - patienttype_info              : Dictionary mapping patient types to configuration dictionaries used by the DES
    - scenarios                     : List of scenario names to simulate
    - print_                        : bool, optional. If True, prints progress and convergence diagnostics
    - M                             : int, optional. Initial number of independent DES runs
    - until_convg                   : bool, optional. If True, doubles M until convergence criteria are met

    Output:
    - Dictionary mapping scenario names to lists of DES simulation outputs. Each entry corresponds to a single DES run
    """

    start_date = pred_date
    horizon = number_of_days
    department_names = ["Ward", "ICU"]
    num_cores = cpu_count()

    simresults = {}

    for scenario in scenarios:
        if print_:
            print(f"Current scenario: {scenario}")

        # Special case: no ward-ICU transitions
        if scenario == "admissions_nul_no_trans":
            patienttype_info["pat_ward_ICU"]["departure_transition_info"] = {"Ward": constantfn(0)}
            patienttype_info["pat_ICU_ward"]["departure_transition_info"] = {"Ward": constantfn(0)}

        # Set scenario-specific arrival rates
        patienttype_info["pat_ward_ICU"]["arrival_info"] = list_scenario_arrival_rates["ward_ICU"]
        patienttype_info["pat_ward_rest"]["arrival_info"] = list_scenario_arrival_rates["ward_rest"]
        patienttype_info["pat_ICU_ward"]["arrival_info"] = list_scenario_arrival_rates["ICU_ward"]
        patienttype_info["pat_ICU_rest"]["arrival_info"] = list_scenario_arrival_rates["ICU_rest"]

        simres = []

        while True:
            if print_:
                print(f"Running {M} simulations on {num_cores} cores...")

            parallel_results = Parallel(n_jobs=num_cores)(
                delayed(perform_DES)(horizon, department_names, patienttype_info, current_patient_info, start_date=start_date, by_day=True) for _ in range(M)
            )

            simres.extend(parallel_results)

            if until_convg:
                ICU_day = np.array([sim["ICU"][number_of_days] for sim in simres])
                ward_day = np.array([sim["Ward"][number_of_days] for sim in simres])

                std_025_ICU = np.std(bootstrap_stat(ICU_day, lambda v: np.nanpercentile(v, 2.5)))
                std_975_ICU = np.std(bootstrap_stat(ICU_day, lambda v: np.nanpercentile(v, 97.5)))

                std_025_ward = np.std(bootstrap_stat(ward_day, lambda v: np.nanpercentile(v, 2.5)))
                std_975_ward = np.std(bootstrap_stat(ward_day, lambda v: np.nanpercentile(v, 97.5)))

                converged = all(
                    [
                        std_025_ICU <= 0.5,
                        std_975_ICU <= 0.5,
                        std_025_ward <= 0.5,
                        std_975_ward <= 0.5,
                    ]
                )
              
                if print_:
                    print(
                        f"Convergence stats: ICU (std q2.5={std_025_ICU:.3f}, "
                        f"std q97.5={std_975_ICU:.3f}), "
                        f"Ward (std q2.5={std_025_ward:.3f}, "
                        f"std q97.5={std_975_ward:.3f}), M={M}"
                    )

                if converged:
                    break
                else:
                    M *= 2
            else:
                break

        simresults[scenario] = simres

    print("perform_simulation_study completed")

    return simresults
