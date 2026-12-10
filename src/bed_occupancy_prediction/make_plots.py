__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "02-12-2026"

from typing import Union

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bed_occupancy_prediction.support_functions.paths import PATH_IMAGES


def plot_historical_occupancy(df_occupancy: pd.DataFrame, department: str, ax=None):
    """
    Creates a plot of the historical bed occupancy for the specified department.

    Input:
    - df_occupancy: DataFrame containing columns ["date", "occupancy"]
    - department: str, "ward" or "ICU"
    """
    sns.lineplot(data=df_occupancy, x="date", y="occupancy", marker="o", ax=ax)
    ax.set_title(f"Historical bed occupancy on the {department}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Number of patients")
    plt.legend()


def make_plots(
    pred_admissions: pd.DataFrame,
    df_new_admittances: pd.DataFrame,
    ICUset: pd.DataFrame,
    Wardset: pd.DataFrame,
    predicted_current_occupancy_ICU: pd.DataFrame,
    predicted_current_occupancy_ward: pd.DataFrame,
    scenarios: str,
    system_information: dict[str, Union[pd.DataFrame, list[dict[str, Union[float, str, dict[str, float]]]], list[float]]],
    pred_date: pd.Timestamp,
    summary_simulation: dict[str, Union[pd.DataFrame, dict]],
):
    """
    Creates a dashboard containing plots of information collected and produced by the other parts of the pipeline.

    Input:
    - pred_admissions: DataFrame containing the predicted admissions
    - df_new_admittances: DataFrame with merged daily admission info
    - ICUset: DataFrame containing patient mutation data for ICU admissions and discharges
    - Wardset: Dataframe containing patient mutation data for ward admissions and discharges
    - predicted_current_occupancy_ICU: Estimated LoS distributions for ICU
    - predicted_current_occupancy_ward: Estimated LoS distributions for ward
    - scenarios: str indicating the current scenario of the pandemic
    - system_information: dict containing system level information on current and historic bed occupancy and patient info
    - pred_date: pd.Timestamp
    - summary_simulation: structured outcomes of simulation study

    Plots produced for dashboard:
    Row 1:
    - Total new admissions to hospital (ward + ICU)
    - Total cumulative admissions to hospital as well as split cumulative per department and prediction
    - Outcomes of survival analysis per department. Showing expected number of the current ward and ICU patients still present after n days
    - CHOIR Logo

    Row 2:
    - Current LoS distribution for patients present in ward
    - Historical LoS distribution for ward patients
    - Daily difference in bed occupancy at the ward
    - Historical and predicted bed occupancy at the ward including confidence bounds

    Row 3:
    - Current LoS distribution for patients present in ICU
    - Historical LoS distribution for ICU patients
    - Daily difference in bed occupancy at the ICU
    - Historical and predicted bed occupancy at the ICU including confidence bounds
    """
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(3, 4, figsize=(32, 18))
    fig.suptitle("COVID-19 Hospital Prediction Dashboard", fontsize=18)

    # PLOT 1: New admissions to hospital
    ax = axes[0, 0]
    sns.lineplot(data=df_new_admittances, x="date", y="number", ax=ax, label="Total new admissions")
    sns.lineplot(data=pred_admissions, x="date", y=scenarios, ax=ax, label="Predicted total")
    ax.set_title("New hospital admissions")
    ax.set_ylabel("Number of patients")

    # PLOT 2: Cumulative admissions
    ax = axes[0, 1]
    sns.lineplot(data=df_new_admittances, x="date", y="cumulative_number", ax=ax, label="Cumulative historical admissions")
    if scenarios == "log":
        sns.lineplot(data=pred_admissions[pred_admissions["date"] >= pred_date], x="date", y="obs", ax=ax, label="Predicted")

    sns.lineplot(data=df_new_admittances, x="date", y="cumulative_number_ward", ax=ax, label="Cumulative historical admissions ward")
    sns.lineplot(data=df_new_admittances, x="date", y="cumulative_number_icu", ax=ax, label="Cumulative historical admissions ICU")

    ax.set_title("Cumulative admissions")
    ax.set_ylabel("Number of patients")

    # PLOT 3: Outcomes survival analysis for current patient population
    ax = axes[0, 2]
    sns.lineplot(data=predicted_current_occupancy_ICU, x="date", y="sum", ax=ax, label="ICU current")
    sns.lineplot(data=predicted_current_occupancy_ward, x="date", y="sum", ax=ax, label="Ward current")
    ax.set_title("Predicted current occupancy")
    ax.set_ylabel("Number of beds")

    # PLOT 4: CHOIR logo
    ax = axes[0, 3]
    img = mpimg.imread(PATH_IMAGES / "Logo_CHOIR.jpeg")
    ax.axis("off")

    # Create inset axes [left, bottom, width, height] in axis fraction (0 to 1)
    inset_ax = ax.inset_axes([0.25, 0.25, 0.5, 0.5])  # 50% size centered
    inset_ax.imshow(img)
    inset_ax.axis("off")
    inset_ax.set_aspect("equal")

    # PLOT 5: LoS distribution for patients currently present in ward
    ax = axes[1, 0]
    ax.hist(system_information["current_LoSs_ward"], bins=len(set(system_information["current_LoSs_ward"])))
    ax.set_title("Distribution of current LoS Ward")
    ax.set_xlabel("Number of days")
    ax.set_ylabel("Number of patients")

    # PLOT 6: Historical LoS distribution ward patients
    ax = axes[1, 1]
    sns.histplot(data=Wardset, x="LoS", bins=range(0, 60), kde=True, ax=ax)
    ax.set_title("Distribution of LoS Ward")

    # PLOT 7: Difference in bed occupancy per day ward
    ax = axes[1, 2]
    difference_per_day = system_information["hist_occupancy_ward"].copy()
    difference_per_day["delta_ward"] = difference_per_day["occupancy"].diff()
    sns.lineplot(data=difference_per_day, x="date", y="delta_ward", ax=ax)
    ax.set_title("Daily difference in bed occupancy Ward")
    ax.set_ylabel("Number of patients")

    difference_per_day_predicted = summary_simulation["pred_df_ward"].copy()
    difference_per_day_predicted["delta_ward"] = difference_per_day_predicted["avg"].diff()
    sns.lineplot(data=difference_per_day_predicted, x="date", y="delta_ward", ax=ax)

    # PLOT 8: Historical and predicted bed occupancy ward
    ax = axes[1, 3]
    plot_historical_occupancy(system_information["hist_occupancy_ward"], "Ward", ax=ax)
    sns.lineplot(data=summary_simulation["pred_df_ward"], x="date", y="avg", marker="o", ax=ax)
    # additional plot for CI
    ax.fill_between(
        summary_simulation["pred_df_ward"]["date"],
        summary_simulation["pred_df_ward"]["lbCI"],
        summary_simulation["pred_df_ward"]["ubCI"],
        color="blue",
        alpha=0.2,
    )

    # PLOT 9: LoS distribution for patients currently present in ICU
    ax = axes[2, 0]
    ax.hist(system_information["current_LoSs_ICU"], bins=len(set(system_information["current_LoSs_ICU"])))
    ax.set_title("Distribution of current LoS ICU")
    ax.set_xlabel("Number of days")
    ax.set_ylabel("Number of patients")

    # PLOT 10: Historical LoS distribution ICU patients
    ax = axes[2, 1]
    sns.histplot(data=ICUset, x="LoS", bins=range(0, 60), kde=True, ax=ax)
    ax.set_title("Distribution of LoS ICU")

    # PLOT 11: Difference in bed occupancy per day ICU
    ax = axes[2, 2]
    difference_per_day = system_information["hist_occupancy_ICU"].copy()
    difference_per_day["delta_ICU"] = difference_per_day["occupancy"].diff()
    sns.lineplot(data=difference_per_day, x="date", y="delta_ICU", ax=ax)
    ax.set_title("Daily difference in bed occupancy ICU")
    ax.set_ylabel("Number of patients")

    difference_per_day_predicted = summary_simulation["pred_df_ICU"].copy()
    difference_per_day_predicted["delta_ICU"] = difference_per_day_predicted["avg"].diff()
    sns.lineplot(data=difference_per_day_predicted, x="date", y="delta_ICU", ax=ax)

    # PLOT 12: Historical and predicted bed occupancy ICU
    ax = axes[2, 3]
    plot_historical_occupancy(system_information["hist_occupancy_ICU"], "ICU", ax=ax)
    sns.lineplot(data=summary_simulation["pred_df_ICU"], x="date", y="avg", marker="o", ax=ax)
    # additional plot for CI
    ax.fill_between(
        summary_simulation["pred_df_ICU"]["date"], 
        summary_simulation["pred_df_ICU"]["lbCI"], 
        summary_simulation["pred_df_ICU"]["ubCI"], 
        color="blue", 
        alpha=0.2,
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.show()

    print("make_plots completed")
