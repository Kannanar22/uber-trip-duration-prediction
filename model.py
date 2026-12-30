"""Degree selection, linear baseline, polynomial model and test evaluation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parent
CLEAN=ROOT/"data"/"uber_trips_clean.csv"
ART=ROOT/"artifacts"; REP=ROOT/"reports"
ART.mkdir(exist_ok=True); REP.mkdir(exist_ok=True)
NUM=["trip_distance_km"]
CAT=["traffic_condition","time_of_day"]
TARGET="trip_duration_min"
SEED=20261229

def make_pipeline(degree):
    # Polynomial expansion after one-hot encoding creates distance × traffic interactions,
    # allowing the distance curve to bend differently under light/moderate/heavy traffic.
    prep=ColumnTransformer([
        ("numeric",PolynomialFeatures(degree=degree,include_bias=False),NUM),
        ("categorical",OneHotEncoder(handle_unknown="ignore"),CAT)
    ])
    return Pipeline([("features",prep),("regressor",LinearRegression())])

def scores(y,pred):
    return {"MAE":float(mean_absolute_error(y,pred)),
            "RMSE":float(np.sqrt(mean_squared_error(y,pred))),
            "R2":float(r2_score(y,pred))}

def run_model():
    df=pd.read_csv(CLEAN)
    X=df[NUM+CAT]; y=df[TARGET]
    X_trainval,X_test,y_trainval,y_test=train_test_split(
        X,y,test_size=.20,random_state=SEED)
    X_train,X_val,y_train,y_val=train_test_split(
        X_trainval,y_trainval,test_size=.25,random_state=SEED)
    # Select degree using validation RMSE, not visual inspection.
    validation=[]
    for degree in range(1,6):
        candidate=make_pipeline(degree)
        candidate.fit(X_train,y_train)
        pred=candidate.predict(X_val)
        validation.append({"degree":degree,**scores(y_val,pred)})
    val_df=pd.DataFrame(validation)
    val_df.to_csv(REP/"degree_validation.csv",index=False)
    best_degree=int(val_df.sort_values("RMSE").iloc[0]["degree"])

    # Train the plain linear baseline and selected polynomial model on all training data.
    baseline=make_pipeline(1)
    baseline.fit(X_trainval,y_trainval)
    baseline_pred=baseline.predict(X_test)
    polynomial=make_pipeline(best_degree)
    polynomial.fit(X_trainval,y_trainval)
    poly_pred=polynomial.predict(X_test)

    result={
        "selected_degree":best_degree,
        "validation_rows":int(len(y_val)),
        "test_rows":int(len(y_test)),
        "linear":scores(y_test,baseline_pred),
        "polynomial":scores(y_test,poly_pred),
        "selection_rule":"Degree 1–5 selected by lowest validation RMSE on training-only validation split.",
        "feature_inputs":NUM+CAT
    }
    (ART/"metrics.json").write_text(json.dumps(result,indent=2))
    joblib.dump(polynomial,ART/"polynomial_model.pkl")
    joblib.dump(baseline,ART/"linear_baseline.pkl")

    # Test predictions and diagnostic plots for selected polynomial model.
    pd.DataFrame({"actual":y_test.to_numpy(),"linear_prediction":baseline_pred,
                  "polynomial_prediction":poly_pred,
                  "polynomial_residual":y_test.to_numpy()-poly_pred}).to_csv(
                      REP/"test_predictions.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,5))
    ax.scatter(y_test,poly_pred,alpha=.75,label="Polynomial predictions")
    lo=min(y_test.min(),poly_pred.min()); hi=max(y_test.max(),poly_pred.max())
    ax.plot([lo,hi],[lo,hi],"--",label="Ideal prediction")
    ax.set_xlabel("Actual duration (min)"); ax.set_ylabel("Predicted duration (min)")
    ax.set_title(f"Polynomial regression: actual vs predicted (degree {best_degree})")
    ax.legend(); fig.tight_layout(); fig.savefig(REP/"predicted_vs_actual.png",dpi=150); plt.close(fig)

    residual=y_test.to_numpy()-poly_pred
    fig,ax=plt.subplots(figsize=(7,5))
    ax.scatter(poly_pred,residual,alpha=.75)
    ax.axhline(0,linestyle="--")
    ax.set_xlabel("Predicted duration (min)"); ax.set_ylabel("Residual (min)")
    ax.set_title("Polynomial model residual plot")
    fig.tight_layout(); fig.savefig(REP/"residual_plot.png",dpi=150); plt.close(fig)

    # Compare metrics and explain selection.
    comparison=pd.DataFrame([
        {"Model":"Linear baseline","Degree":1,**result["linear"]},
        {"Model":f"Polynomial (degree {best_degree})","Degree":best_degree,**result["polynomial"]}
    ])
    comparison.to_csv(REP/"model_comparison.csv",index=False)
    print(json.dumps(result,indent=2))
    print("\\nValidation scores:\\n",val_df.to_string(index=False))
    return result

if __name__=="__main__":
    run_model()
