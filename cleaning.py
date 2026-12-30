"""Cleaning pipeline for the synthetic ride-hailing trips."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT/"data"/"uber_trips_raw.csv"
CLEAN_PATH = ROOT/"data"/"uber_trips_clean.csv"

def clean_trips(raw: pd.DataFrame):
    df = raw.copy()
    audit = []

    def log(step, before, after, affected, details):
        audit.append({"Cleaning step":step, "Rows before":int(before),
                      "Rows after":int(after), "Rows removed / values changed":int(affected),
                      "Details":details})

    # Drop exact duplicate records first.
    before=len(df)
    df=df.drop_duplicates()
    log("Remove exact duplicate rows",before,len(df),before-len(df),
        "Drop byte-for-byte duplicate trip records.")

    # Normalize categories before imputing missing category labels.
    before=len(df)
    old_traffic=df["traffic_condition"].astype("string")
    old_tod=df["time_of_day"].astype("string")
    df["traffic_condition"]=old_traffic.str.strip().str.lower().map(
        {"light":"Light","moderate":"Moderate","heavy":"Heavy"})
    df["time_of_day"]=old_tod.str.strip().str.lower().map(
        {"morning":"Morning","afternoon":"Afternoon","evening":"Evening","night":"Night"})
    changed=int((old_traffic.fillna("")!=df["traffic_condition"].fillna("")).sum()
                +(old_tod.fillna("")!=df["time_of_day"].fillna("")).sum())
    log("Standardize traffic and time labels",before,len(df),changed,
        "Trim whitespace and map labels to canonical title-case categories.")

    # Convert measurements; non-positive values are impossible for a trip.
    for col in ["trip_distance_km","trip_duration_min"]:
        df[col]=pd.to_numeric(df[col],errors="coerce")
    before=len(df)
    invalid=(df["trip_distance_km"]<=0)|(df["trip_duration_min"]<=0)
    invalid_count=int(invalid.sum())
    df.loc[invalid,["trip_distance_km","trip_duration_min"]]=np.nan
    log("Flag impossible measurements",before,len(df),invalid_count,
        "Set zero/negative distance or duration to missing; invalid measurements are not meaningful.")

    # Remove extreme physical outliers using domain thresholds.
    before=len(df)
    extreme=(df["trip_distance_km"]>60)|(df["trip_duration_min"]>240)
    extreme_count=int(extreme.sum())
    df=df.loc[~extreme].copy()
    log("Remove extreme trip outliers",before,len(df),extreme_count,
        "Remove trips above 60 km or 240 minutes; these are deliberately corrupted records in this teaching dataset.")

    # Never impute target; drop missing target. Impute missing distance by median.
    before=len(df)
    missing_target=int(df["trip_duration_min"].isna().sum())
    df=df.dropna(subset=["trip_duration_min"])
    log("Drop rows with missing target",before,len(df),missing_target,
        "Trip duration is the supervised target and is not imputed.")

    before=len(df)
    missing_distance=int(df["trip_distance_km"].isna().sum())
    df["trip_distance_km"]=df["trip_distance_km"].fillna(df["trip_distance_km"].median())
    log("Median-impute missing distance",before,len(df),missing_distance,
        "Use median distance to preserve rows; median is robust to skew.")

    before=len(df)
    missing_cat=int(df["traffic_condition"].isna().sum()+df["time_of_day"].isna().sum())
    df=df.dropna(subset=["traffic_condition","time_of_day"])
    log("Drop rows with missing categories",before,len(df),before-len(df),
        f"Removed rows with unknown traffic/time labels ({missing_cat} missing category values).")

    before=len(df)
    df=df.drop_duplicates(subset=["trip_id"],keep="first")
    log("Enforce unique trip IDs",before,len(df),before-len(df),
        "Keep first record for each trip_id.")
    df["trip_distance_km"]=df["trip_distance_km"].astype(float)
    df["trip_duration_min"]=df["trip_duration_min"].astype(float)
    df["traffic_condition"]=df["traffic_condition"].astype("category")
    df["time_of_day"]=df["time_of_day"].astype("category")
    return df.reset_index(drop=True),pd.DataFrame(audit)

def run_cleaning():
    raw=pd.read_csv(RAW_PATH)
    clean,audit=clean_trips(raw)
    clean.to_csv(CLEAN_PATH,index=False)
    audit.to_csv(ROOT/"reports"/"cleaning_audit.csv",index=False)
    return clean,audit

if __name__=="__main__":
    clean,audit=run_cleaning()
    print(audit.to_string(index=False))
    print(f"Saved {len(clean)} cleaned trips.")
