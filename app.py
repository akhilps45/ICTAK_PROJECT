from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from gst_forecast_pro_ensemble import forecast_single
from datetime import datetime
from dateutil.relativedelta import relativedelta

app = FastAPI()

# Allow frontend calls
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

@app.get("/forecast")
def forecast(state: str = Query(...), months: int = Query(6)):
    results = []
    start = datetime(2025, 6, 1)  # Forecast starts after May 2025

    for i in range(months):
        date = start + relativedelta(months=i)
        try:
            value = forecast_single(state, date.year, date.month, force_capping=True)
            results.append({
                "month": date.strftime("%B"),
                "year": date.year,
                "gst": value
            })
        except Exception as e:
            results.append({
                "month": date.strftime("%B"),
                "year": date.year,
                "gst": None,
                "error": str(e)
            })

    return results
