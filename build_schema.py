import os
import pandas as pd
import json

CLEAN_FOLDER = "clean_dataset"
SCHEMA_FILE = "schema.json"

def build_schema():
    schema = {}

    files = [f for f in os.listdir(CLEAN_FOLDER) if f.endswith(".csv")]
    if not files:
        print("No cleaned CSVs found.")
        return

    for file in files:
        path = os.path.join(CLEAN_FOLDER, file)
        df = pd.read_csv(path, nrows=200)  # sample for speed

        schema[file] = {
            "columns": list(df.columns),
            "row_count": len(df),
            "numeric_columns": [
                col for col in df.columns
                if str(df[col].dtype) in ["int64", "float64"]
            ],
            "string_columns": [
                col for col in df.columns
                if str(df[col].dtype) == "object"
            ]
        }

    with open(SCHEMA_FILE, "w") as f:
        json.dump(schema, f, indent=4)

    print(f"Schema saved → {SCHEMA_FILE}")


if __name__ == "__main__":
    build_schema()
