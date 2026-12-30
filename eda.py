"""Generate EDA charts and a short interpretation for cleaned trips."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"uber_trips_clean.csv"
OUT=ROOT/"reports"; OUT.mkdir(exist_ok=True)

def run_eda():
    df=pd.read_csv(DATA)
    df.describe(include="all").transpose().to_csv(OUT/"summary_statistics.csv")
    sns.set_theme()
    fig,ax=plt.subplots(figsize=(7,4))
    ax.hist(df["trip_distance_km"],bins=25,edgecolor="black",alpha=.75)
    ax.set_title("Trip distance distribution (km)")
    fig.tight_layout(); fig.savefig(OUT/"distance_distribution.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    ax.hist(df["trip_duration_min"],bins=25,edgecolor="black",alpha=.75)
    ax.set_title("Trip duration distribution (minutes)")
    fig.tight_layout(); fig.savefig(OUT/"duration_distribution.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    sns.scatterplot(data=df,x="trip_distance_km",y="trip_duration_min",
                    hue="traffic_condition",style="time_of_day",alpha=.75,ax=ax)
    ax.set_title("Distance vs duration by traffic and time of day")
    fig.tight_layout(); fig.savefig(OUT/"distance_vs_duration.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    sns.lineplot(data=df,x="trip_distance_km",y="trip_duration_min",
                 hue="traffic_condition",errorbar=None,ax=ax)
    ax.set_title("Average trip duration by distance and traffic")
    fig.tight_layout(); fig.savefig(OUT/"traffic_distance_curves.png",dpi=150); plt.close(fig)
    notes=(
        "EDA interpretation\n"
        "1. Trip duration increases with trip distance, but the increase is curved rather than perfectly straight.\n"
        "2. Heavy traffic produces longer trips and a steeper distance-related increase than light traffic.\n"
        "3. Time of day adds further variation, reflecting peak-period congestion in the synthetic generator.\n"
        "4. A single straight-line distance effect cannot fully represent the curvature and traffic-specific distance effects. "
        "PolynomialFeatures combined with one-hot traffic/time features creates distance powers and their interactions, "
        "allowing different curves by traffic condition.\n"
        "These patterns are deliberately built into synthetic data for demonstration; they are not measured Uber operating data."
    )
    (OUT/"eda_interpretation.txt").write_text(notes)
    print(notes)

if __name__=="__main__":
    run_eda()
