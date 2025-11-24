# agents/anomaly_agent.py

import pandas as pd
import numpy as np
import json

def detect_anomalies(df: pd.DataFrame):
    """
    Detects statistical outliers in numeric columns using:
    - Z-score
    - IQR
    - Sudden change detection
    """

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

    if len(numeric_cols) == 0:
        return {"error": "No numeric data for anomaly detection"}

    anomalies = {}

    for col in numeric_cols:
        series = df[col]

        # Z-Score
        z_scores = (series - series.mean()) / series.std()
        z_outliers = df[np.abs(z_scores) > 3]

        # IQR
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        iqr_outliers = df[(series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)]

        # Sudden Change Detection
        pct_change = series.pct_change().fillna(0) * 100
        sudden_changes = df[np.abs(pct_change) > 40]  # Threshold

        anomalies[col] = {
            "zscore_outliers": z_outliers.to_dict(orient="records"),
            "iqr_outliers": iqr_outliers.to_dict(orient="records"),
            "sudden_changes": sudden_changes.to_dict(orient="records"),
            "pct_change": pct_change.tolist()
        }

    return anomalies
