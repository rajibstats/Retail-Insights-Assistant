# nlp_sql_agent.py
import os
import re
import pandas as pd
import duckdb
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv 

load_dotenv()
os.environ['GOOGLE_API_KEY'] = os.getenv('gemini_api_key')


def normalize_table_name(name: str) -> str:
    """
    Convert file name to a SQL-safe table name:
    Example: 'Amazon Sale Report' -> 'amazon_sale_report'
    """
    name = name.lower()
    name = re.sub(r'[^a-z0-9]+', '_', name)
    return name.strip("_")


class NLPSQLAgent:
    def __init__(self, clean_folder="clean_dataset"):
        self.clean_folder = clean_folder
        self.tables = {}            # {safe_table_name: path}
        self.table_name_map = {}    # {original: safe}
        self.schema_text = ""

        # print("📌 Loading cleaned CSV schema...")
        self.load_tables()
        self.build_schema_text()

        # print("📌 Initializing Gemini model...")
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0
        )

    # -----------------------------------------------------
    # Load CSVs and create SQL-safe table names
    # -----------------------------------------------------
    def load_tables(self):
        for file in os.listdir(self.clean_folder):
            if file.endswith(".csv"):
                original_name = os.path.splitext(file)[0]   # "Amazon Sale Report"
                safe_name = normalize_table_name(original_name)  # "amazon_sale_report"

                file_path = os.path.join(self.clean_folder, file)

                self.tables[safe_name] = file_path
                self.table_name_map[original_name] = safe_name

        # print(f"📌 Found {len(self.tables)} CSV tables:")
        # for k in self.tables:
        #     print("  -", k)

    # -----------------------------------------------------
    # Convert schema into LLM readable format
    # -----------------------------------------------------
    def build_schema_text(self):
        lines = []
        for safe_name, path in self.tables.items():
            df = pd.read_csv(path, nrows=5)
            cols = ", ".join(df.columns)
            lines.append(f"Table `{safe_name}` → columns: {cols}")
        self.schema_text = "\n".join(lines)

    # -----------------------------------------------------
    # Build LLM prompt
    # -----------------------------------------------------
    def build_prompt(self, question):
        return f"""
You are an expert SQL generator for DuckDB.

Here is the available schema (use ONLY these table names):

{self.schema_text}

Rules:
- ALWAYS use table names EXACTLY as shown (lowercase, underscores).
- Never use spaces in table names.
- Only return SQL. No explanation.
- Use DuckDB functions such as STRFTIME() when needed.

User question:
{question}
"""

    # -----------------------------------------------------
    # Generate SQL
    # -----------------------------------------------------
    def generate_sql(self, question):
        prompt = self.build_prompt(question)
        try:
            result = self.llm.invoke(prompt)
            sql = result.content.strip()

            # remove ```sql ``` blocks if present
            sql = sql.replace("```sql", "").replace("```", "").strip()

            return sql if len(sql) > 5 else None

        except Exception as e:
            print("❌ LLM Error:", e)
            return None

    # -----------------------------------------------------
    # Execute SQL using DuckDB
    # -----------------------------------------------------
    def execute_sql(self, sql):
        try:
            con = duckdb.connect()

            # create correct table names
            for safe_name, path in self.tables.items():
                con.execute(
                    f"CREATE TABLE {safe_name} AS SELECT * FROM read_csv_auto('{path}')"
                )

            df = con.execute(sql).fetchdf()
            return df

        except Exception as e:
            print("❌ SQL Execution Error:", e)
            print("SQL that failed:", sql)
            return None

    # -----------------------------------------------------
    # Main ask() method
    # -----------------------------------------------------
    def ask(self, question):
        print(f"\n User: {question}")

        sql = self.generate_sql(question)
        # print(f"\n💡 Generated SQL:\n{sql}")

        result = self.execute_sql(sql)

        return {
            "sql": sql,
            "result": result
        }
