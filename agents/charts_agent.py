# agents/chart_agent.py
   
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import base64
import io

def generate_chart(df: pd.DataFrame):
    """
    Automatically detects numeric column and plots a line chart or bar chart.
    Returns base64 PNG + short caption.
    """

    # Pick columns
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    non_numeric_cols = df.select_dtypes(exclude=['int64', 'float64']).columns

    if len(numeric_cols) == 0:
        return {"error": "No numeric column available for chart."}

    y = numeric_cols[0]     # first numeric column
    x = non_numeric_cols[0] if len(non_numeric_cols) > 0 else None

    plt.figure(figsize=(8,4))

    if x:
        plt.plot(df[x], df[y])
        plt.xticks(rotation=45)
        caption = f"Line trend of {y} by {x}"
    else:
        plt.plot(df[y])
        caption = f"Line trend of {y}"

    plt.title(caption)
    plt.tight_layout()

    # Convert to base64
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    encoded_image = base64.b64encode(buffer.read()).decode("utf-8")
    plt.close()

    return {
        "image_base64": encoded_image,
        "caption": caption
    }
