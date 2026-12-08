# Bed Occupancy Prediction — Instructions

## What you received

| File | Description |
|---|---|
| `bed-occupancy-prediction.tar` | The Docker image |
| `compose.yaml` | Run configuration |
| `INSTRUCTIONS.md` | This file |

## Prerequisites

- Docker Desktop is installed and running (check the whale icon in your system tray).

---

## Step 1 — Set up your folder

Unzip `bop-container.zip` anywhere on your PC, e.g. to `C:\Users\<name>\Documents\`.

The unzipped folder already contains everything you need:

```
C:\Users\<name>\Documents\bop-container
    bed-occupancy-prediction.tar
    compose.yaml
    INSTRUCTIONS.md
    inputs\
    outputs\
```

---

## Step 2 — Place your input file

Copy your input file into the `inputs\` folder and name it **`input_data.csv`**:

```
C:\Users\<name>\Documents\bop-container\inputs\input_data.csv
```

---

## Step 3 — Load the Docker image

Open **Command Prompt** or **PowerShell** and run:

```
cd C:\Users\<name>\Documents\bop-container
docker load -i bed-occupancy-prediction.tar
```

You only need to do this once.

---

## Step 4 — Run the prediction

In Command Prompt or PowerShell, navigate to your working folder:

```
cd C:\Users\<name>\Documents\bop-container
```

Then run:

```
docker compose up
```

The tool will start, print progress to the screen, and exit when finished.

---

## Step 5 — Retrieve your output

Results are written to the `outputs\` folder:

```
C:\Users\<name>\Documents\bop-container\outputs\hospital_output.json
```

---

## Changing parameters

Open `compose.yaml` in Notepad and edit the values under `environment`:

| Parameter | Description | Example values |
|---|---|---|
| `INPUT_FN` | Input filename (must be in `inputs\`) | `input_data.csv` |
| `SCENARIO` | Growth scenario | `log`, `flat`, `exp`, `peak` |
| `NUMBER_OF_DAYS` | Forecast horizon in days | `5`, `7`, `14` |
| `LANGUAGE` | Output language | `NL`, `EN` |

Save the file and run `docker compose up` again.
