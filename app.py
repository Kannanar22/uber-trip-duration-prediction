"""Streamlit dashboard for Uber-style polynomial trip-duration regression."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Ride Duration Polynomial Regression",page_icon="🚕",layout="wide")
st.title("🚕 Ride Duration Prediction")
st.caption("Uber-style synthetic trip data · Polynomial Regression · Distance, traffic and time of day")
st.info("This is a synthetic educational project. It is not Uber proprietary data and does not describe Uber's actual production models.")

raw_path=ROOT/"data"/"uber_trips_raw.csv"
clean_path=ROOT/"data"/"uber_trips_clean.csv"
raw=pd.read_csv(raw_path)
clean=pd.read_csv(clean_path)
metrics=json.loads((ROOT/"artifacts"/"metrics.json").read_text())
poly=joblib.load(ROOT/"artifacts"/"polynomial_model.pkl")
linear=joblib.load(ROOT/"artifacts"/"linear_baseline.pkl")

# 1. Raw dataset inspection.
st.header("1. Dataset Before Cleaning")
st.subheader("Dataset Before Cleaning")
a,b,c,d=st.columns(4)
a.metric("Raw rows",f"{len(raw):,}")
b.metric("Columns",len(raw.columns))
c.metric("Missing cells",int(raw.isna().sum().sum()))
d.metric("Exact duplicate rows",int(raw.duplicated().sum()))
quality=pd.DataFrame({
    "Column":raw.columns,
    "Missing values":[int(raw[col].isna().sum()) for col in raw.columns],
    "Data type":[str(raw[col].dtype) for col in raw.columns]
})
st.write("Raw data quality summary")
st.dataframe(quality,width="stretch",hide_index=True)
st.write("Raw uncleaned trip records")
st.dataframe(raw,width="stretch",height=300)
label_traffic=raw["traffic_condition"].dropna().astype(str)
label_tod=raw["time_of_day"].dropna().astype(str)
st.caption(
    f"Label inspection: traffic labels as stored = {label_traffic.nunique()} distinct values; "
    f"time-of-day labels as stored = {label_tod.nunique()} distinct values. "
    "Whitespace/case variants are intentionally present."
)
invalid_distance=int((pd.to_numeric(raw["trip_distance_km"],errors="coerce")<=0).sum())
invalid_duration=int((pd.to_numeric(raw["trip_duration_min"],errors="coerce")<=0).sum())
extreme_distance=int((pd.to_numeric(raw["trip_distance_km"],errors="coerce")>60).sum())
extreme_duration=int((pd.to_numeric(raw["trip_duration_min"],errors="coerce")>240).sum())
st.write(f"Detected impossible values: {invalid_distance} non-positive distances and {invalid_duration} non-positive durations. "
         f"Extreme values above cleaning limits: {extreme_distance} distances over 60 km and {extreme_duration} durations over 240 minutes.")

# 2. Cleaning audit.
st.header("2. Data Cleaning Steps")
audit_path=ROOT/"reports"/"cleaning_audit.csv"
audit=pd.read_csv(audit_path)
st.write("The cleaning script has already been run to create the cleaned dataset. The audit below reports each operation and its effect.")
st.dataframe(audit,width="stretch",hide_index=True)
st.caption("Rules: remove exact duplicates; standardize category text; set non-positive distance/duration to missing; remove trips above 60 km or 240 minutes; never impute target duration; median-impute missing distance; drop missing categories; keep one row per trip ID.")

# 3. Cleaned dataset.
st.header("3. Dataset After Cleaning")
st.subheader("Dataset After Cleaning")
e,f,g=st.columns(3)
e.metric("Cleaned rows",f"{len(clean):,}")
f.metric("Rows removed",f"{len(raw)-len(clean):,}")
g.metric("Remaining missing cells",int(clean.isna().sum().sum()))
st.write("Cleaned dataset used for EDA, training and evaluation")
st.dataframe(clean,width="stretch",height=300)
st.download_button("Download cleaned dataset CSV",clean.to_csv(index=False).encode("utf-8"),
                   "uber_trips_clean.csv","text/csv")
st.subheader("Cleaned dataset summary statistics")
st.dataframe(clean.describe(include="all").transpose(),width="stretch")

# 4. EDA.
st.header("4. Exploratory Data Analysis")
left,right=st.columns(2)
with left:
    st.plotly_chart(px.histogram(clean,x="trip_distance_km",nbins=25,title="Trip distance distribution (km)"),
                    width="stretch")
with right:
    st.plotly_chart(px.histogram(clean,x="trip_duration_min",nbins=25,title="Trip duration distribution (minutes)"),
                    width="stretch")
fig=px.scatter(clean,x="trip_distance_km",y="trip_duration_min",color="traffic_condition",
               symbol="time_of_day",hover_data=["trip_id"],title="Distance vs duration by traffic and time of day")
st.plotly_chart(fig,width="stretch")
fig=px.scatter(clean,x="trip_distance_km",y="trip_duration_min",color="traffic_condition",
               trendline="lowess",title="Nonlinear trend by traffic condition")
st.plotly_chart(fig,width="stretch")
st.markdown("""
**EDA interpretation**
- Trip duration generally increases as distance increases, but the increase is curved.
- Heavy traffic creates longer durations and a stronger distance-related penalty than light traffic.
- Time of day contributes additional variation, representing peak-period congestion.
- A single straight line cannot adequately represent both curvature and traffic-specific distance effects.
""")

# 5. Evaluation.
st.header("5. Model Evaluation")
st.write(f"Polynomial degree selected by validation RMSE: **{metrics['selected_degree']}**. "
         "Degrees 1–5 were tested on a validation split from the training data; the test set was held out until final evaluation.")
comp=pd.DataFrame([
    {"Model":"Linear baseline","MAE":metrics["linear"]["MAE"],"RMSE":metrics["linear"]["RMSE"],"R²":metrics["linear"]["R2"]},
    {"Model":f"Polynomial degree {metrics['selected_degree']}","MAE":metrics["polynomial"]["MAE"],
     "RMSE":metrics["polynomial"]["RMSE"],"R²":metrics["polynomial"]["R2"]}
])
st.subheader("Linear vs polynomial regression — held-out test set")
st.dataframe(comp.style.format({"MAE":"{:.2f}","RMSE":"{:.2f}","R²":"{:.3f}"}),
             width="stretch",hide_index=True)
m1,m2,m3=st.columns(3)
m1.metric("Polynomial MAE",f"{metrics['polynomial']['MAE']:.2f} min")
m2.metric("Polynomial RMSE",f"{metrics['polynomial']['RMSE']:.2f} min")
m3.metric("Polynomial R²",f"{metrics['polynomial']['R2']:.3f}")
val_path=ROOT/"reports"/"degree_validation.csv"
if val_path.exists():
    st.subheader("Polynomial degree selection — validation results")
    val=pd.read_csv(val_path)
    st.dataframe(val,width="stretch",hide_index=True)
    st.plotly_chart(px.line(val,x="degree",y="RMSE",markers=True,title="Validation RMSE by polynomial degree"),
                    width="stretch")
for filename,title in [("predicted_vs_actual.png","Predicted vs actual (test set)"),
                       ("residual_plot.png","Residual plot (test set)")]:
    p=ROOT/"reports"/filename
    if p.exists():
        st.subheader(title)
        st.image(str(p),width="stretch")
linear_rmse=metrics["linear"]["RMSE"]; poly_rmse=metrics["polynomial"]["RMSE"]
if poly_rmse < linear_rmse:
    st.success(f"The selected polynomial model reduced test RMSE by {linear_rmse-poly_rmse:.2f} minutes versus the linear baseline. This supports the nonlinear pattern in this synthetic dataset.")
else:
    st.warning("The selected polynomial model did not improve test RMSE in this split. Prefer the simpler model unless further validation supports the added complexity.")
st.caption("Metrics are test-set results. Lower MAE/RMSE is better; higher R² is better. A good score does not prove causation or guarantee real-world performance.")

# Interactive prediction widget.
st.subheader("Try a trip-duration prediction")
with st.form("trip_prediction"):
    col1,col2,col3=st.columns(3)
    with col1:
        distance=st.slider("Trip distance (km)",1.0,60.0,12.0,0.5)
    with col2:
        traffic=st.selectbox("Traffic condition",["Light","Moderate","Heavy"])
    with col3:
        tod=st.selectbox("Time of day",["Morning","Afternoon","Evening","Night"])
    submitted=st.form_submit_button("Predict trip duration",type="primary")
if submitted:
    sample=pd.DataFrame([{"trip_distance_km":distance,"traffic_condition":traffic,"time_of_day":tod}])
    pred=float(poly.predict(sample)[0])
    st.metric("Predicted trip duration",f"{max(0,pred):.1f} minutes")
    st.caption("Prediction is generated by the saved polynomial model trained on synthetic data.")
