import os
import pandas as pd
import numpy as np
import re

RAW_FOLDER = "Sales Dataset"      # raw folder
CLEAN_FOLDER = "clean_data"       # output folder

os.makedirs(CLEAN_FOLDER, exist_ok=True)


# ---------- Helper Functions ---------- #

def clean_column_name(col):
    if col is None:
        return None
    col = str(col)
    col = col.replace("(", "").replace(")", "")
    col = col.replace("/", "_").replace("-", "_")
    col = re.sub(r'[^A-Za-z0-9_]+', '_', col)   # remove symbols
    col = re.sub('_+', '_', col)                # merge multiple _
    return col.strip("_").lower()               # final clean


def clean_numeric(val):
    if pd.isna(val):
        return np.nan
    val = str(val).replace("₹", "").replace("$", "")
    val = val.replace(",", "")
    val = re.sub(r"[^\d\.-]", "", val)  # keep only numbers
    if val.strip() == "":
        return np.nan
    try:
        return float(val)
    except:
        return np.nan


def try_convert_dates(df):
    for col in df.columns:
        if "date" in col or "time" in col:
            try:
                df[col] = pd.to_datetime(df[col], errors="ignore")
            except:
                pass
    return df


# ---------- Main Cleaning ---------- #

def clean_csv_file(file_path, file_name):
    print(f"Cleaning: {file_name}")

    df = pd.read_csv(file_path, low_memory=False)

    # Drop unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^unnamed", case=False)]

    # Clean column names
    df.columns = [clean_column_name(c) for c in df.columns]

    # Trim whitespace
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

    # Remove empty rows
    df.dropna(how="all", inplace=True)

    # Convert numeric-looking columns
    for col in df.columns:
        if df[col].dtype == object:
            # If 70% values look numeric → convert
            sample = df[col].dropna().astype(str).head(50)
            numeric_like = sample.str.contains(r"\d", regex=True).mean()
            if numeric_like > 0.7:
                df[col] = df[col].apply(clean_numeric)

    # Try parsing dates
    df = try_convert_dates(df)

    # Save cleaned CSV
    save_path = os.path.join(CLEAN_FOLDER, file_name)
    df.to_csv(save_path, index=False)
    print(f"Saved cleaned file → {save_path}\n")


# ---------- Run on all CSVs ---------- #

def run_cleaning():
    files = [f for f in os.listdir(RAW_FOLDER) if f.endswith(".csv")]

    if not files:
        print("No CSV files found in raw dataset folder.")
        return

    for file in files:
        clean_csv_file(
            file_path=os.path.join(RAW_FOLDER, file),
            file_name=file
        )

    print("\n✅ Cleaning complete! Cleaned files saved to clean_data/\n")


if __name__ == "__main__":
    run_cleaning()
