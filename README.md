# Parking-Induced Congestion Intelligence

AI-driven detection of illegal parking hotspots and quantification of their
impact on traffic flow, built for the Gridlock Hackathon 2.0 Round 2
Prototype Phase.

## Data usage and compliance

All hotspot detection, impact scoring, persistence analysis, and enforcement
recommendations are computed **exclusively from the parking violation dataset
provided by HackerEarth**. No external datasets are merged into or used for the
analysis.

The optional TomTom Traffic Flow API is used **only as an independent
validation layer** — it checks whether already-detected hotspots correlate
with live road congestion. It contributes no data to the analysis, does not
affect hotspot detection or scoring, and the entire system runs and produces
all results with it disabled. It is off by default.

## What this does

1. Loads raw parking violation records.
2. Detects geographic hotspots using DBSCAN spatial clustering.
3. Computes a transparent Impact Score per hotspot (density x violation
   severity x road importance — see `approach.md` for full methodology).
4. Surfaces time-of-day patterns per hotspot.
5. Generates concrete enforcement recommendations (which junctions, what
   time, how many patrol units).
6. Displays everything in an interactive dashboard.

## Project structure

```
parking_intel/
├── README.md
├── approach.md                  # Full methodology writeup
├── requirements.txt
├── data/
│   └── (place the real dataset CSV here)
├── src/
│   ├── data_processing.py       # Loading, cleaning, feature engineering
│   ├── hotspot_detection.py     # Clustering + impact scoring + recommendations
│   └── app.py                   # Streamlit dashboard
└── outputs/
    ├── hotspot_summary.csv
    └── enforcement_recommendations.csv
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the dashboard

1. Download the real dataset from the hackathon's provided link and save
   it as `data/parking_data.csv` (or any path you like).
2. Run:

```bash
cd src
streamlit run app.py
```

3. In the sidebar, set "Dataset path" to wherever you saved the CSV
   (e.g. `../data/parking_data.csv`).
4. Adjust the clustering parameters (hotspot radius, minimum violations)
   to suit your area of interest.

## Running the pipeline standalone (without the dashboard)

```bash
cd src
python data_processing.py      # sanity-check the feature engineering
python hotspot_detection.py    # run full pipeline, saves CSVs to outputs/
```

## Testing with synthetic data

If you want to test the pipeline before downloading the full 298k-row
dataset, a synthetic data generator matching the real schema is included:

```bash
python src/generate_test_data.py
```

This creates `data/synthetic_parking_data.csv` with the same column
structure as the real dataset, useful for quick iteration.

## Notes on the dataset

The real dataset has ~298,450 rows across 169 junctions and 54 police
stations in Bengaluru (Nov 2023 - Apr 2024). It does not include a direct
congestion/traffic-speed measurement — see `approach.md` for how we handle
this limitation transparently via a proxy Impact Score.
