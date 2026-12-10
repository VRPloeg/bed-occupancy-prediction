# Pandemic Bed Occupancy Prediction Model

This project implements a model which predicts ward and ICU bed occupancy for pandemic patients on a timescale of 1-7 days ahead based on EHR data. It is based on the Poisson Arrival Location Model (PALM) and the methods introduced by [S. Baas, et al.](https://doi.org/10.1007/s10729-021-09553-5) and works with Kaplan-Meier estimators for patient flow and length of stay and Richards' curve models for the prediction of inflow. The Python code is an adapted version of the original prototype implementation in R, increasing stability and ease of integration in real-life healthcare settings and research.

## Features

- Calculates conditional probabilities for patient transitions (e.g., from ward to ICU)
- Predicts hospital occupancy based on current inpatients
- Computes expected bed occupancy over time

### Container usage
#### Build instructions:
```
docker build -t bed-occupancy-prediction:latest .
docker save bed-occupancy-prediction:latest -o bop-container\bed-occupancy-prediction.tar
```
#### Usage instructions:
See [here](bop-container/INSTRUCTIONS.md).

## Code Dependency Diagram

```mermaid
flowchart TD
    main["main"] --> create_datasets["create_datasets"]
    main --> predict_inflow["predict_inflow"]
    main --> predict_inflow_icu_ward["predict_inflow_icu_ward"]
    main --> survival_analysis["survival_analysis"]
    main --> predict_current_occupancy["predict_current_occupancy"]
    main --> get_system_information["get_system_information"]
    main --> perform_simulation_study["perform_simulation_study"]
    main --> summarise_simulations["summarise_simulations"]
    main --> make_plots["make_plots"]

    create_datasets --> standardize_data["standardize_data"]
    survival_analysis --> support_functions_condprobs["support_functions_condprobs"]
    predict_current_occupancy --> support_functions_current_occupancy["support_functions_current_occupancy"]
    get_system_information --> support_functions_get_system_information["support_functions_get_system_information"]
    get_system_information --> remove_transfer_paths
    perform_simulation_study --> perform_DES["perform_DES"]
    perform_simulation_study --> support_functions_perform_simulation_study["support_functions_perform_simulation_study"]
    perform_DES --> support_functions_perform_DES["support_functions_perform_DES"]
```

## File contents
  
- `create_datasets`

  Creating various dataframes containing data on patient movement through the departments, structured into the format required by downstream scripts.

- `standardize_data`

  Preprocesses raw CSV-file containing patient record input from the input language into the required.
  
- `predict_inflow`

  Predicting the total inflow of patients for the desired number of days ahead.
  
- `predict_inflow_icu_ward` 

  Predicts the number of expected admissions into ICU and ward departments based on the prediction produced by `predict_inflow` and historical observations.
  
- `survival_analysis`

  Applying Kaplan-Meier techniques for estimating LoS-distributions.

- `support_functions_condprobs`

  Module used in `survival_analysis` containing supporting functions.
  
- `predict_current_occupancy`

  Forecasts the expected future ward and ICU occupancy contributed by the currently admitted patients, based on the current patient population and the conditional probabilities of continued stay obtained by `survival_analysis`.
  
- `support_functions_current_occupancy`

  Module used in `predict_current_occupancy` containing supporting functions.

- `get_system_information`
  
  Collects patient information based on current ICU and ward occupancy, including probabilities of transitions and conditional lengths of stay (LoS). 

- `remove_transfer_paths` _(Optional)_

  Module used in to exclude patients entering via other hospitals when necessary.

- `support_functions_get_system_information`

  Module used in `get_system_information` containing supporting functions.

- `perform_simulation_study`
  
  Performs a simulation study using repeated discrete event simulations (DES). Simulation output is aggregated to daily occupancy counts.

- `support_functions_perform_simulation_study`
  
  Module used in `perform_simulation_study` containing supporting functions.

- `perform_DES`
  
  Performs the DES of patient flow through the hospital consisting of ward and ICU, needed for the logic in `perform_simulation_study`.

- `support_functions_perform_DES`
  
  Module used in `perform_DES` containing supporting functions.

- `summarise_simulations`
  
  Aggregates the output simulation trajectories, obtained in `perform_simulation_study` into an expected occupancy and prediction intervals.

- `make_plots`
  
  Based on the outputs of the other modules in the package, this creates visualizations of the forecasts and LoS distribution. 

- `make_plots_landscape`
  
  Based on the outputs of the other modules in the package, this creates more elaborate visualizations of the forecasts, LoS distribution, Kaplan-Meier estimates and inflow. 

- `main`

  Entry point for running the full pipeline: from data standardization to occupancy prediction.

## Development Notes

- This is a translation from a validated R codebase.
- Accuracy depends on high-quality input data coming from the EHR of a hospital following the structure specified in the file [required_data.txt](bop-container/required_data.txt).
- The functions are modular for easy integration with dashboards or other analytics pipelines.

## License
See the [license](LICENSE) file.

## Contact

For questions or collaboration:
- Author       : Victor R. Ploeg
- Email        : v.r.ploeg@utwente.nl
- Institution  : University of Twente, EEMCS-SOR
- Funding      : ZonMw project 10710062310031 & HORIZON Europe project RAPIDE.

Funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Health and Digital Executive Agency (HaDEA). Neither the European Union nor the granting authority can be held responsible for them.


Created on Python 3.13.2
