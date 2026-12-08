__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

import copy
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from bed_occupancy_prediction.support_functions.perform_DES import (
    rnhpois,
    sample_remaining_LoS,
)


def sample_from_dict(prob_dict: dict[str, float]) -> str:
    """
    Sample a key from a dictionary of probabilities.

    Input:
    - prob_dict: dict mapping outcomes to (non-normalized) probabilities

    Output:
    - str containing key corresponding to one sampled outcome

    Raises:
        - ValueError if dictionary is empty or probabilities sum to zero
    """
    if not prob_dict:
        raise ValueError("Probability dictionary is empty.")

    keys, probs = zip(*prob_dict.items())
    probs = np.array(probs, dtype=float)

    total = probs.sum()
    if total <= 0:
        raise ValueError(f"Probabilities must sum to > 0, got {probs}")
    probs /= total
    return np.random.choice(keys, p=probs)


def perform_DES(
    horizon: int,
    department_names: List[str],
    patienttype_info: Dict[str, dict],
    current_patient_info: List[dict],
    return_logbook: bool = False,
    start_date: Optional[datetime] = None,
    by_day: bool = True,
) -> Union[pd.DataFrame, tuple[pd.DataFrame, list[dict[str, object]]]]:
    """
    Performs a discrete-event simulation (DES) of patient flow through a hospital system consisting of two
    departments: ward and ICU.

    The simulation starts at time t = 0 with an initial set of patients already present in the system and simulates
    arrivals, departures, and transitions until the specified time horizon is reached.

    Time is measured in continuous days.

    Input:
    - horizon               : Simulation horizon in days
    - department_names      : List of strings containing names of departments
    - patienttype_info      : Dict mapping patient types to configuration dictionaries containing information such as departure and arrival distributions
    - current_patient_info  : List of dicts containing information on patients present at t = 0
    - return_logbook        : If True, returns a detailed event logbook
    - start_date            : Start date of simulation, corresponding to t = 0, required if by_day = True
    - by_day                : If True, aggregates the trajectory to daily occupancy counts

    Output:
    - pd.DataFrame with simulated occupancy per department over time
    - optionally, a list of event logbook dictionaries if return_logbook = True
    """
    cur_time = 0.0

    # Next arrival time per patient type
    arrival_times_per_type = {}

    for ptype, ptype_info in patienttype_info.items():
        arrival_dist = ptype_info.get("arrival_distribution")

        if arrival_dist is None:
            arrival_times_per_type[ptype] = float("inf")

        elif arrival_dist == "NHPois":
            arrival_times_per_type[ptype] = rnhpois(
                cur_time + 1e-9,  # avoid arrivals exactly at t = 0
                ptype_info["arrival_info"]["cumulative_intensity_NHPP"],
                ptype_info["arrival_info"]["inv_cumulative_intensity_NHPP"],
            )

    # Keeping track of departures
    departure_times = [float("inf")]
    list_pat_in_system = []

    # Current system state
    state = {dept: 0 for dept in department_names}

    # Initialize current patients
    for current_patient in current_patient_info:
        ptype = sample_from_dict(current_patient["prob_types"])
        current_patient["type"] = ptype

        remaining_los = sample_remaining_LoS(
            current_patient["LOS_init"], patienttype_info[ptype]["departure_dist_info"]["cdf"], patienttype_info[ptype]["departure_dist_info"]["icdf"]
        )

        current_patient["departure_time"] = cur_time + remaining_los
        departure_times.append(cur_time + remaining_los)
        current_patient["LOS"] = current_patient["LOS_init"] + remaining_los
        state[current_patient["department"]] += 1
        list_pat_in_system.append(current_patient)

    # Simulation trajectory storage
    trajectory = [state.copy()]
    jump_times = [0.0]
    logbook = []

    # Main event loop
    while cur_time < horizon:
        min_arrival = min(arrival_times_per_type.values())
        min_departure = min(departure_times)

        if np.isinf(min_arrival) and np.isinf(min_departure):
            break

        # Arrival event
        if min_arrival < min_departure:
            cur_time = min_arrival
            arriving_ptype = next(k for k, v in arrival_times_per_type.items() if v == min_arrival)

            # Create new patient from template
            new_patient = copy.deepcopy(patienttype_info[arriving_ptype])
            new_patient["type"] = arriving_ptype

            # Set patient attributes
            los = new_patient["departure_dist_info"]["icdf"](np.random.rand())
            new_patient["LOS"] = los
            departure_time = cur_time + los
            new_patient["departure_time"] = departure_time
            departure_times.append(departure_time)

            # Assign to department
            dept_probs = new_patient["department_arrival_info"]
            dept = sample_from_dict(dept_probs)
            new_patient["department"] = dept
            state[dept] += 1
            list_pat_in_system.append(new_patient)

            if patienttype_info[arriving_ptype]["arrival_distribution"] == "NHPois":
                arrival_times_per_type[arriving_ptype] = rnhpois(
                    cur_time + 1e-9,  # avoid arrivals at exactly t = 0
                    patienttype_info[arriving_ptype]["arrival_info"]["cumulative_intensity_NHPP"],
                    patienttype_info[arriving_ptype]["arrival_info"]["inv_cumulative_intensity_NHPP"],
                )

        # Departure event
        else:
            cur_time = min_departure
            idx = departure_times.index(min_departure)
            departing_patient = list_pat_in_system[idx - 1]
            state[departing_patient["department"]] -= 1
            del list_pat_in_system[idx - 1]
            del departure_times[idx]

            info_ptype = patienttype_info[departing_patient["type"]]
            los = departing_patient["LOS"]
            trans_probs_dept = {d: f(los) for d, f in info_ptype.get("departure_transition_info", {}).items()}
            total_prob = sum(trans_probs_dept.values())

            uniform_draw = np.random.uniform()
            if uniform_draw < total_prob:
                new_dept = sample_from_dict(trans_probs_dept)
                state[new_dept] += 1

                trans_probs_type = {t: f(los) for t, f in info_ptype.get("type_transition_info", {}).items()}
                new_type = sample_from_dict(trans_probs_type)

                new_patient = copy.deepcopy(patienttype_info[new_type])
                new_patient["type"] = new_type
                los = new_patient["departure_dist_info"]["icdf"](np.random.rand())
                new_patient["LOS"] = los
                new_patient["departure_time"] = cur_time + los
                new_patient["department"] = new_dept
                departure_times.append(cur_time + los)
                list_pat_in_system.append(new_patient)

        trajectory.append(state.copy())
        jump_times.append(cur_time)

        if return_logbook:
            page = {
                "time": cur_time,
                "arrival_times": arrival_times_per_type.copy(),
                "LOS cur pat": [p["LOS"] for p in list_pat_in_system],
                "types cur pat": [p["type"] for p in list_pat_in_system],
                "dep times cur pat": [p["departure_time"] for p in list_pat_in_system],
                "dept cur pat": [p["department"] for p in list_pat_in_system],
                "state system": state.copy(),
            }
            logbook.append(page)

    # Convert trajectory to DataFrame
    df_traj = pd.DataFrame(trajectory)
    df_traj["jump_time"] = jump_times

    if by_day:
        if start_date is None:
            raise ValueError("by_day=True requires start_date to be set")

        df_traj["date"] = [start_date + timedelta(days=float(t)) for t in jump_times]

    if by_day:
        df_traj["date"] = pd.to_datetime(df_traj["date"]).dt.floor("D")

        # Explicitly sort by day
        df_traj = df_traj.sort_values("jump_time")

        # Day 0: take first observation t = 0
        first_day = df_traj["date"].iloc[0]

        df_day0 = df_traj[df_traj["date"] == first_day].iloc[[0]]
        df_rest = df_traj[df_traj["date"] != first_day].groupby("date").last().reset_index()

        df_traj = pd.concat([df_day0, df_rest], ignore_index=True)
        full_range = pd.date_range(start=start_date, end=start_date + timedelta(days=horizon), freq="D")
        df_traj = df_traj.set_index("date").reindex(full_range)
        df_traj = df_traj.infer_objects(copy=False)
        df_traj.rename(columns={"index": "date"}, inplace=True)

    return (df_traj, logbook) if return_logbook else df_traj
