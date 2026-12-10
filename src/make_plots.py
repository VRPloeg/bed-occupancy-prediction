__author__ = "Victor R. Ploeg"
__email__ = "v.r.ploeg@utwente.nl"
__version__ = "10-12-2026"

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
    ax.tick_params(axis="x", labelsize=13)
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
    - Historical LoS distribution for ward patients
    - Historical and predicted bed occupancy at the ward including confidence bounds
    - RAPIDE logo

    Row 2:
    - Historical LoS distribution for ICU patients
    - Historical and predicted bed occupancy at the ICU including confidence bounds
    - CHOIR logo
    """
    sns.set_theme(
        style="whitegrid",
        font_scale=1.8,
        rc={
            "font.size": 18,
            "axes.titlesize": 24,
            "axes.labelsize": 22,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 18,
            "legend.title_fontsize": 20,
            "figure.titlesize": 28,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(32, 18))
    fig.suptitle("Bed Occupancy Prediction Dashboard", fontsize=30)

    # PLOT 1: Historical LoS distribution ward patients
    ax = axes[0, 0]
    sns.histplot(data=Wardset, x="LoS", bins=range(0, 60), kde=True, ax=ax)
    ax.set_title("Distribution of LoS Ward")

    # PLOT 2: Historical and predicted bed occupancy ward
    ax = axes[0, 1]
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

    # PLOT 3: RAPIDE logo
    ax = axes[0, 2]
    img = mpimg.imread(PATH_IMAGES / "Logo_RAPIDE.png")
    ax.axis("off")

    # Create inset axes [left, bottom, width, height] in axis fraction (0 to 1)
    inset_ax = ax.inset_axes([0.1, 0.25, 0.75, 0.75])  # 50% size centered
    inset_ax.imshow(img)
    inset_ax.axis("off")
    inset_ax.set_aspect("equal")

    # PLOT 4: Historical LoS distribution ICU patients
    ax = axes[1, 0]
    sns.histplot(data=ICUset, x="LoS", bins=range(0, 60), kde=True, ax=ax)
    ax.set_title("Distribution of LoS ICU")

    # PLOT 5: Historical and predicted bed occupancy ICU
    ax = axes[1, 1]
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

    # PLOT 6: CHOIR logo
    ax = axes[1, 2]
    img = mpimg.imread(PATH_IMAGES / "Logo_CHOIR.jpeg")
    ax.axis("off")

    # Create inset axes [left, bottom, width, height] in axis fraction (0 to 1)
    inset_ax = ax.inset_axes([0.2, 0.25, 0.6, 0.6]) # 60% size centered
    inset_ax.imshow(img)
    inset_ax.axis("off")
    inset_ax.set_aspect("equal")

    plt.tight_layout(rect = [0, 0.03, 1, 0.97])
    plt.show()

    print("make_plots completed")
