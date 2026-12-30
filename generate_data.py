"""Generate deterministic synthetic ride-hailing trip data."""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20261229
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "uber_trips_raw.csv"

def generate_data(n=360, seed=SEED):
    rng = np.random.default_rng(seed)
    distance = rng.uniform(1, 35, n)
    traffic = rng.choice(["Light", "Moderate", "Heavy"], n, p=[.36, .40, .24])
    tod = rng.choice(["Morning", "Afternoon", "Evening", "Night"], n,
                     p=[.25, .25, .30, .20])
    traffic_mult = pd.Series(traffic).map(
        {"Light": 1.00, "Moderate": 1.22, "Heavy": 1.58}).to_numpy()
    tod_add = pd.Series(tod).map(
        {"Morning": 3.0, "Afternoon": 0.0, "Evening": 5.0, "Night": -1.0}).to_numpy()
    # Distance-squared term creates a genuine nonlinear relationship.
    duration = (4.5 + (2.05*distance + .027*distance**2)*traffic_mult
                + tod_add + rng.normal(0, 3.2, n))
    duration = np.maximum(duration, 3).round(1)
    df = pd.DataFrame({
        "trip_id": [f"TRIP{20001+i}" for i in range(n)],
        "trip_distance_km": distance.round(2),
        "traffic_condition": traffic,
        "time_of_day": tod,
        "trip_duration_min": duration
    })
    # Deliberate quality defects for the cleaning exercise.
    for idx, col in [(8,"trip_distance_km"),(23,"trip_duration_min"),
                     (74,"traffic_condition"),(118,"time_of_day"),
                     (203,"trip_distance_km")]:
        df.loc[idx, col] = np.nan
    df.loc[31,"traffic_condition"]="heavy "
    df.loc[32,"traffic_condition"]="HEAVY"
    df.loc[42,"traffic_condition"]=" moderate"
    df.loc[91,"time_of_day"]="evening "
    df.loc[92,"time_of_day"]="NIGHT"
    df.loc[130,"trip_distance_km"]=-4.5
    df.loc[131,"trip_distance_km"]=0
    df.loc[155,"trip_duration_min"]=-12
    df.loc[156,"trip_duration_min"]=0
    df.loc[240,"trip_duration_min"]=420
    df.loc[260,"trip_distance_km"]=180
    df.loc[280,"trip_duration_min"]=0.2
    df = pd.concat([df, df.iloc[[15,16]]], ignore_index=True)
    return df

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    generate_data().to_csv(OUT, index=False)
    print(f"Wrote {OUT}")
