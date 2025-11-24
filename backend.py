# backend.py

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from agents.nlp_sql_agent import NLPSQLAgent
from agents.insights_agent import generate_insights
from langchain_google_genai import ChatGoogleGenerativeAI
import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv

load_dotenv()

# -----------------------
# Initialize LLM
# -----------------------
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# -----------------------
# State Definition
# -----------------------
class RetailChatState(TypedDict):
    messages: List[BaseMessage]
    mode: Literal["qa", "summarize"]
    question: str
    table: List[dict]
    insights: str
    answer: str
    branch_mode: str

# -----------------------
# Nodes
# -----------------------
def user_input_node(state):
    state["messages"].append(HumanMessage(content=state["question"]))
    return state

def mode_branch_node(state):
    state["branch_mode"] = state["mode"]
    return state

def nlp_sql_node(state):
    agent = NLPSQLAgent()
    res = agent.ask(state["question"])
    df = res.get("result")
    state["table"] = df.to_dict(orient="records") if df is not None else []
    return state

def insights_node(state):
    df = pd.DataFrame(state.get("table", []))
    resp = generate_insights(df)
    state["insights"] = getattr(resp, "content", str(resp))
    # state["messages"].append(AIMessage(content=state["insights"]))
    return state

def summarization_node(state: RetailChatState):
    table = pd.DataFrame(state.get("table", []))
    table_json = table.to_json(orient="records")

    prompt = f"""
You are a Retail Data Analyst assistant.

The user requested a **detailed summary** of the data.

SQL Results (JSON):
{table_json}

Previously generated insights:
{state.get("insights", "")}

Instructions:
- Provide a detailed, human-readable summary for a business audience.
- Highlight key metrics, top categories, and trends.
- Point out anomalies, growth, or declines.
- Include small table snippets or examples if relevant.
- Explain in natural language; do not show raw SQL or full tables.
"""
    response = llm.invoke(prompt)
    summary_text = getattr(response, "content", str(response))

    state["answer"] = summary_text
    state["messages"].append(AIMessage(content=summary_text))
    return state

def final_answer_node(state):
    table = pd.DataFrame(state.get("table", []))
    table_json = table.to_json(orient="records")
    prompt = f"""
You are a Retail Data Analyst.

User Question: {state['question']}

SQL Results (JSON):
{table_json}

Insights:
{state['insights']}

Task:
- Answer concisely and clearly in natural language.
- Include only key findings, no full table or SQL.
"""
    resp = llm.invoke(prompt)
    answer_text = getattr(resp, "content", str(resp))
    state["answer"] = answer_text
    state["messages"].append(AIMessage(content=answer_text))
    return state

# -----------------------
# RetailAssistant Class
# -----------------------
class RetailAssistant:
    def __init__(self):
        self.checkpointer = InMemorySaver()
        self.graph = StateGraph(RetailChatState)

        # Add nodes
        self.graph.add_node("user_input", user_input_node)
        self.graph.add_node("mode_branch", mode_branch_node)
        self.graph.add_node("nlp_sql", nlp_sql_node)
        self.graph.add_node("insights", insights_node)
        self.graph.add_node("summarization", summarization_node)
        self.graph.add_node("final_answer", final_answer_node)

        # Linear flow
        self.graph.add_edge(START, "user_input")
        self.graph.add_edge("user_input", "mode_branch")
        self.graph.add_edge("mode_branch", "nlp_sql")
        self.graph.add_edge("nlp_sql", "insights")

        # Conditional branching
        def check_mode(state):
            return "final_answer" if state["branch_mode"] == "qa" else "summarization"
        self.graph.add_conditional_edges("insights", check_mode)

        # Terminal nodes
        self.graph.add_edge("final_answer", END)
        self.graph.add_edge("summarization", END)

        # Compile graph
        self.chatbot = self.graph.compile(checkpointer=self.checkpointer)

    def query(self, question: str, mode: str = "qa", messages: List[BaseMessage] = None):
        if messages is None:
            messages = []

        state = {
            "messages": messages.copy(),
            "mode": mode,
            "question": question,
            "table": [],
            "insights": "",
            "answer": "",
            "branch_mode": ""
        }
        config = {"configurable": {"thread_id": "retail_thread"}}

        result = self.chatbot.invoke(state, config)
        return result  


# # Compile graph
# chatbot = graph.compile(checkpointer=checkpointer)

# # -----------------------
# # Example Usage
# # -----------------------
# if __name__ == "__main__":
#     state = {
#         "messages": [],
#         "mode": "summarize",
#         "question": "How much revenue came from orders with promotions?",
#         "table": [],
#         "insights": "",
#         "answer": "",
#         "branch_mode": ""
#     }
#     config = {"configurable": {"thread_id": "retail_thread"}}

#     result = chatbot.invoke(state, config)
#     print("---------------------------------------------------------------")
#     print(f'AI : {result["answer"]}')

#     # Show full message history
#     print("\nConversation Messages:")
#     for msg in result["messages"]:
#         role = "Human" if isinstance(msg, HumanMessage) else "AI"
#         print(f"{role}: {msg.content}")

#     # Second example: QA mode
#     state["question"] = "Show top 3 sizes by total sales"
#     state["mode"] = "qa"
#     state["messages"] = []  # clear messages for new thread
#     result = chatbot.invoke(state, config)
#     print("---------------------------------------------------------------")
#     print(f'AI : {result["answer"]}')
