# evaluate_model_vs_actual.py

import pandas as pd
from gst_forecast_pro_ensemble import forecast_single, load_data

# Load cleaned dataset
df = load_data("gst_final_ready_for_model.csv")
df = df.sort_values(["STATE", "DATE"]).reset_index(drop=True)

# Prepare evaluation records
results = []
states = df["STATE"].unique()

# Evaluate on last 6 months per state
for state in states:
    df_state = df[df["STATE"] == state].dropna(subset=["TOTAL"]).sort_values("DATE")
    
    if len(df_state) < 18:
        continue  # Skip states with insufficient data

    last_months = df_state.tail(6)
    
    for _, row in last_months.iterrows():
        year = int(row["YEAR"])
        month = int(row["MONTH"])
        actual = row["TOTAL"]

        try:
            predicted = forecast_single(state, year, month)
            error = predicted - actual
            error_pct = (error / actual * 100) if actual else None

            results.append({
                "STATE": state.title(),
                "YEAR": year,
                "MONTH": month,
                "MONTH_NAME": row["DATE"].strftime("%B"),
                "ACTUAL_GST_CRORES": round(actual, 2),
                "PREDICTED_GST_CRORES": round(predicted, 2),
                "ERROR_CRORES": round(error, 2),
                "ERROR_PERCENT": round(error_pct, 2) if error_pct is not None else None
            })

        except Exception as e:
            results.append({
                "STATE": state.title(),
                "YEAR": year,
                "MONTH": month,
                "MONTH_NAME": row["DATE"].strftime("%B"),
                "ACTUAL_GST_CRORES": round(actual, 2),
                "PREDICTED_GST_CRORES": None,
                "ERROR_CRORES": None,
                "ERROR_PERCENT": None,
                "ERROR_MSG": str(e)
            })

# Save and show
df_results = pd.DataFrame(results)
df_results.to_csv("model_vs_actual_results.csv", index=False)
df_results.to_excel("model_vs_actual_results.xlsx", index=False)

print("✅ Evaluation complete.")
print("Saved to: model_vs_actual_results.csv + .xlsx")
