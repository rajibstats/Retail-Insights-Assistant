# agents/insight_agent.py

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
import json
import os

# ---------------------------------
# Load API Key
# ---------------------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("gemini_api_key")

# ---------------------------------
# Initialize LLM
# ---------------------------------
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# ---------------------------------
# Prompt Template for Insights
# ---------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
"""
You are a Retail Data Insights Analyst.

Your job:
- Take a pandas dataframe (converted to JSON).
- Analyze patterns, trends, outliers, and meaningful insights.
- Write clear business-ready insights for retail decision makers.Let it be short and precise.

STRICT RULES:
- DO NOT generate SQL.
- DO NOT hallucinate missing columns.
- Base ALL insights ONLY on the dataframe provided.
- Provide 3 sections:
    1. Key Insights  
    2. Trends & Patterns  
    3. Recommendations  
"""),

    ("human",
"""
Here is the result dataframe from a SQL query:

DATAFRAME (JSON):
{dataframe_json}

Provide insights.
""")
])

# ---------------------------------
# Insight Generation Function
# ---------------------------------
def generate_insights(df: pd.DataFrame):
    df_json = df.to_json(orient="records")

    chain = prompt | llm
    
    result = chain.invoke({"dataframe_json": df_json})
    return result

# # ---------------------------------
# # Test Run
# # ---------------------------------
# if __name__ == "__main__":
#     # Example small dataframe
#     sample_data = {
#         "store": ["A", "A", "B", "B"],
#         "item": ["Pen", "Book", "Pen", "Bag"],
#         "sales": [120, 340, 90, 180]
#     }

#     df = pd.DataFrame(sample_data)

#     print("\nInput Dataframe:")
#     print(df)

#     insights = generate_insights(df)
#     print("\nGenerated Insights:")
#     print(insights.content)
