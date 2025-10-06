# train_and_save_models_pro.py
from gst_forecast_pro_ensemble import train_all_states

if __name__ == "__main__":
    print("[INFO] Training per-state models with LightGBM, Prophet & Ensemble…")
    train_all_states()
    print("[INFO] Done. Check models/ for artifacts and model_training_summary.csv")
