
# LangGraph: NLP → SQL → Execute → Insights → Chart → Final Answer


from langgraph.graph import StateGraph, END
from typing import TypedDict, Optional, List, Dict
from pathlib import Path
from datetime import datetime
import json
import pandas as pd

# Import your agents
from agents.nlp_sql_agent import NLPSQLAgent
from agents.insights_agent import generate_insights
from typing import TypedDict, Optional, List, Dict



# -------------------------
# State for LangGraph
# -------------------------

class RetailState(TypedDict):
    question: str
    messages: Optional[List[Dict]]  # for multi-turn context
    sql: Optional[str]
    table: Optional[List[Dict]]
    insights: Optional[str]
    answer: Optional[str]


# Node 1 — NLP → SQL → Execute
def nlp_sql_node(state: RetailState):
    agent = NLPSQLAgent()  # initialize your existing NLPSQLAgent
    result = agent.ask(state["question"])
    df = result.get("result")
    
    if df is None:
        raise Exception("SQL execution failed")

    return {
        "sql": result.get("sql"),
        "table": df.to_dict(orient="records"),
        "preview": df.head().to_dict(orient="records")
    }

# Node 2 — Insights
def insights_node(state: RetailState):
    import pandas as pd
    df = pd.DataFrame(state["table"])
    resp = generate_insights(df)
    text = resp.content if hasattr(resp, "content") else str(resp)
    return {"insights": text}

# Node 3 — Final Answer
from langchain_google_genai import ChatGoogleGenerativeAI
import pandas as pd

# Initialize LLM (reuse your Gemini model)


def final_answer_node(state: RetailState):
    question = state["question"]
    table = pd.DataFrame(state.get("table", []))
    insights = state.get("insights", "") 
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    # Convert table to JSON for LLM
    table_json = table.to_json(orient="records")

    # Build prompt for final answer
    prompt = f"""
You are a Retail Data Analyst.

User Question: {question}

Here are the SQL results as JSON:
{table_json}

Here are some insights from the data:
{insights}

Task:
- Answer the question clearly in natural language.
- Summarize the key findings.
- If relevant, you can present a small table snippet.
- Do NOT include raw SQL unless absolutely needed.
"""

    # Invoke LLM
    response = llm.invoke(prompt)
    answer_text = response.content if hasattr(response, "content") else str(response)

    return {"answer": answer_text}




from langgraph.graph import StateGraph

def build_graph():
    graph = StateGraph(RetailState)

    graph.add_node("nlp_sql", nlp_sql_node)
    graph.add_node("insights", insights_node)
    graph.add_node("final_answer", final_answer_node)

    graph.set_entry_point("nlp_sql")
    graph.add_edge("nlp_sql", "insights")
    graph.add_edge("insights", "final_answer")
    graph.set_finish_point("final_answer")

    return graph.compile()



if __name__ == "__main__":
    graph_app = build_graph()

    state = {
        "question": "How much revenue came from orders with promotions?",
        "messages": []
    }

    result = graph_app.invoke(state)
    print("\n========== FINAL ANSWER ==========")
    print(result["answer"])



