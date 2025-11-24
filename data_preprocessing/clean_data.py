import os
import pandas as pd

INPUT_FOLDER = "Sales Dataset"            # raw CSV folder
OUTPUT_FOLDER = "clean_dataset"  # cleaned CSV folder

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def clean_column_name(col):
    col = col.strip().replace(" ", "_").replace("-", "_")
    col = col.replace(".", "_").replace("/", "_")
    col = col.lower()
    return col

def remove_garbage_rows(df):
    # Remove rows that have all NaN / empty / commas
    df = df.dropna(how="all")
    
    # Remove rows where all values are blank strings
    df = df[~df.apply(lambda row: all(str(x).strip() == "" for x in row), axis=1)]
    return df

def clean_csv(file_path, output_path):
    try:
        df = pd.read_csv(file_path, dtype=str, low_memory=False)
    except:
        df = pd.read_csv(file_path, encoding="ISO-8859-1", dtype=str, low_memory=False)

    # Strip whitespace from column names
    df.columns = [clean_column_name(col) for col in df.columns]

    # Remove unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^unnamed")]

    # Remove garbage rows
    df = remove_garbage_rows(df)

    # Strip strings inside cells
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

    # Replace empty strings with NaN
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    # Fill NaNs intelligently
    df = df.fillna({
        col: "unknown" if df[col].dtype == "object" else 0
        for col in df.columns
    })

    # Save clean file
    df.to_csv(output_path, index=False)
    print(f"✔ Saved cleaned file → {output_path}")

def process_all():
    print("\n🧹 Cleaning all CSV files...\n")
    
    for file in os.listdir(INPUT_FOLDER):
        if file.endswith(".csv"):
            input_path = os.path.join(INPUT_FOLDER, file)
            output_path = os.path.join(OUTPUT_FOLDER, file)

            print(f"Cleaning: {file}")
            clean_csv(input_path, output_path)

    print("\n✅ Cleaning complete! All files saved in clean_dataset/")

if __name__ == "__main__":
    process_all()
