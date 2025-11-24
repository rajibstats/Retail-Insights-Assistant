# test_pipeline.py
import os
import json
import base64
from datetime import datetime
from pathlib import Path

import pandas as pd

# --- Try to import the agents using likely filenames ---
try:
    from agents.nlp_sql_agent import NLPSQLAgent
except Exception as e:
    raise ImportError("Could not import NLPSQLAgent from agents.nlp_sql_agent: " + str(e))

# insight agent: function name generate_insights (may return object or str)
try:
    from agents.insights_agent import generate_insights
except Exception:
    # fallback: older filename
    try:
        from agents.insights_agent import generate_insights
    except Exception as e:
        raise ImportError("Could not import generate_insights from agents.insight_agent (or agents.insights_agent): " + str(e))

# chart agent: try multiple names
chart_fn = None
try:
    from agents.charts_agent import generate_chart as _chart_fn
    chart_fn = _chart_fn
except Exception:
    try:
        from agents.charts_agent import generate_chart as _chart_fn
        chart_fn = _chart_fn
    except Exception:
        chart_fn = None  # optional

# anomaly agent
try:
    from agents.anamoly_agent import detect_anomalies
except Exception:
    try:
        from agents.anamoly_agent import detect_anomalies
    except Exception:
        detect_anomalies = None  # optional


# -------------------------
# Configuration
# -------------------------
DATASET_FOLDER = "Sales Dataset"  # update if your unzipped folder path differs
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Helpers
# -------------------------
def save_base64_image(b64str: str, out_path: Path) -> Path:
    b = base64.b64decode(b64str)
    with open(out_path, "wb") as f:
        f.write(b)
    return out_path

def print_df_preview(df: pd.DataFrame, n=5):
    pd.set_option("display.max_columns", 30)
    print(df.head(n))
    pd.reset_option("display.max_columns")


# -------------------------
# Full pipeline runner
# -------------------------
def run_pipeline(question: str):
    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70 + "\n")

    # ---- 1) Instantiate agent (loads CSVs & schemas) ----
    print("[1/5] Initializing NLPSQLAgent (loads CSVs & builds schemas)...")
    agent = NLPSQLAgent(dataset_folder=DATASET_FOLDER)

    # ---- 2) Generate SQL & execute (agent.ask returns dict with keys sql, df, error) ----
    print("[2/5] Generating SQL and executing on DuckDB...")
    res = agent.ask(question)
    sql = res.get("sql")
    df = res.get("df")
    error = res.get("error")

    print("\n=== Generated SQL ===")
    print(sql or "(no SQL produced)")

    if error:
        print("\n❌ ERROR:")
        print(error)
        return

    if df is None or (isinstance(df, dict) and "error" in df):
        print("\n❌ No dataframe returned or an execution error occurred.")
        print(df)
        return

    # Show preview
    print("\n=== SQL Output (preview) ===")
    try:
        print_df_preview(df, n=5)
    except Exception as e:
        print("Could not preview dataframe:", e)

    print("\n=== Output shape ===")
    try:
        print(df.shape)
    except Exception:
        print("Cannot determine shape")

    # ---- 3) Insights generation ----
    print("\n[3/5] Generating insights from result dataframe...")
    try:
        insight_resp = generate_insights(df)
        # support LangChain style response with .content
        if hasattr(insight_resp, "content"):
            insights_text = insight_resp.content
        else:
            insights_text = str(insight_resp)
    except Exception as e:
        insights_text = f"Insight generation failed: {e}"

    print("\n=== Insights ===")
    print(insights_text)

    # Save insights to file
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    insights_file = OUTPUT_DIR / f"insights_{ts}.txt"
    insights_file.write_text(insights_text, encoding="utf-8")
    print(f"\nInsights saved to: {insights_file}")

    # ---- 4) Chart generation (optional) ----
    if chart_fn is not None:
        print("\n[4/5] Generating chart from dataframe...")
        try:
            chart_result = chart_fn(df)
            # Chart agent expected to return dict with image_base64 and caption OR path
            if isinstance(chart_result, dict):
                # if image_base64 present
                if "image_base64" in chart_result:
                    caption = chart_result.get("caption", "chart")
                    b64 = chart_result["image_base64"]
                    chart_path = OUTPUT_DIR / f"chart_{ts}.png"
                    save_base64_image(b64, chart_path)
                    print("Chart saved to:", chart_path)
                    print("Chart caption:", caption)
                elif "path" in chart_result:
                    print("Chart created at:", chart_result["path"])
                else:
                    print("Chart agent returned:", chart_result)
            elif isinstance(chart_result, str) and chart_result.endswith(".png"):
                print("Chart saved to:", chart_result)
            else:
                print("Chart agent returned:", chart_result)
        except Exception as e:
            print("Chart generation failed:", e)
    else:
        print("\n[4/5] Chart agent not available (skipping).")

    # ---- 5) Anomaly detection (optional) ----
    if detect_anomalies is not None:
        print("\n[5/5] Running anomaly detection...")
        try:
            anomalies = detect_anomalies(df)
            # Pretty print a small summary
            anomalies_file = OUTPUT_DIR / f"anomalies_{ts}.json"
            anomalies_file.write_text(json.dumps(anomalies, indent=2), encoding="utf-8")
            print("Anomalies saved to:", anomalies_file)
            # Print short summary
            if isinstance(anomalies, dict):
                keys = list(anomalies.keys())
                print("Detected anomaly columns:", keys[:5])
        except Exception as e:
            print("Anomaly detection failed:", e)
    else:
        print("\n[5/5] Anomaly agent not available (skipping).")

    print("\nPipeline completed successfully.")


# -------------------------
# Run as script
# -------------------------
if __name__ == "__main__":
    # You can change this question interactively or hard-code tests
    test_q = "What is the total sales amount for each month?"
    run_pipeline(test_q)

    # Example: to run other tests, add more calls:
    # run_pipeline("Which product line underperformed in Q4?")
