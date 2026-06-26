"""
Data processing pipeline for parking violation hotspot intelligence.

Loads raw parking violation data, parses the multi-label violation_type
field, extracts temporal features, and prepares the dataset for
hotspot detection and impact scoring.
"""
import pandas as pd
import numpy as np
import ast
import re


def parse_violation_list(raw):
    """violation_type comes as a string like '["WRONG PARKING","NO PARKING"]'.
    Parse it into an actual Python list."""
    if pd.isna(raw):
        return []
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        # fallback: extract quoted strings
        return re.findall(r'"([^"]+)"', str(raw))


# Road-importance weights: violations on main roads or near critical
# infra cause proportionally more congestion impact than a side-street
# violation. These weights are an explainable design choice, not a
# black box -- documented clearly in the approach writeup.
VIOLATION_WEIGHTS = {
    "WRONG PARKING": 1.0,
    "NO PARKING": 1.0,
    "PARKING IN A MAIN ROAD": 2.5,
    "PARKING ON FOOTPATH": 1.3,
    "DOUBLE PARKING": 2.0,
    "PARKING NEAR ROAD CROSSING": 2.2,
    "PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC": 1.8,
    "DEFECTIVE NUMBER PLATE": 0.3,
    "REFUSE TO GO FOR HIRE": 0.5,
}
DEFAULT_WEIGHT = 1.0


def violation_impact_weight(violation_list):
    """Each violation entry can have multiple tags; take the max weight
    since the most severe violation type drives the congestion impact."""
    if not violation_list:
        return DEFAULT_WEIGHT
    weights = [VIOLATION_WEIGHTS.get(v, DEFAULT_WEIGHT) for v in violation_list]
    return max(weights)


def load_and_process(filepath, nrows=None):
    """Main entry point: load raw CSV and return a fully feature-engineered
    DataFrame ready for hotspot scoring."""
    df = pd.read_csv(filepath, nrows=nrows)

    # Parse timestamps. The raw data is stored in UTC (note the "+00"
    # suffix), but Bengaluru is UTC+5:30 (Asia/Kolkata). Without this
    # conversion, every violation's "hour" is off by 5.5 hours -- e.g.
    # a violation at 00:28 UTC is actually 5:58 AM local time. This
    # matters a lot here since the whole point of time-of-day buckets
    # is to tell enforcement teams when to deploy, so getting local
    # time right is not optional.
    df["created_datetime"] = pd.to_datetime(
        df["created_datetime"], errors="coerce", utc=True
    )
    df = df.dropna(subset=["created_datetime", "latitude", "longitude"])
    df["created_datetime"] = df["created_datetime"].dt.tz_convert("Asia/Kolkata")

    df["hour"] = df["created_datetime"].dt.hour
    df["day_of_week"] = df["created_datetime"].dt.dayofweek  # 0=Mon
    df["date"] = df["created_datetime"].dt.date
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Time-of-day bucket (used for enforcement scheduling recommendations)
    def time_bucket(h):
        if 6 <= h < 10:
            return "morning_peak"
        if 10 <= h < 16:
            return "midday"
        if 16 <= h < 20:
            return "evening_peak"
        if 20 <= h < 24:
            return "night"
        return "late_night"

    df["time_bucket"] = df["hour"].apply(time_bucket)

    # Parse violation types and compute impact weight
    df["violation_list"] = df["violation_type"].apply(parse_violation_list)
    df["violation_weight"] = df["violation_list"].apply(violation_impact_weight)
    df["is_main_road"] = df["violation_list"].apply(
        lambda lst: "PARKING IN A MAIN ROAD" in lst
    )
    df["n_violations_tagged"] = df["violation_list"].apply(len)

    # Clean junction name -- "No Junction" means it's a mid-block location
    df["has_junction"] = df["junction_name"].fillna("No Junction") != "No Junction"

    return df


if __name__ == "__main__":
    df = load_and_process("/home/claude/parking_intel/data/synthetic_parking_data.csv")
    print("Processed shape:", df.shape)
    print(df[["latitude", "longitude", "hour", "time_bucket", "violation_weight",
              "is_main_road", "has_junction"]].head(10))
    print()
    print("Time bucket distribution:")
    print(df["time_bucket"].value_counts())
    print()
    print("Violation weight distribution:")
    print(df["violation_weight"].describe())
