from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from agents.nlp_sql_agent import NLPSQLAgent
import pandas as pd
from agents.insights_agent import generate_insights
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv 
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# -------------------------------
# State definition
# -------------------------------
class RetailChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # conversation history
    mode: str  # 'qa' or 'summarize'
    question: str
    table: list  # always store last SQL result
    insights: str  # store last insights

# -------------------------------
# Nodes
# -------------------------------
def user_input_node(state: RetailChatState):
    # Append user question as HumanMessage
    state["messages"].append(HumanMessage(content=state.get("question", "")))
    return state

def nlp_sql_node(state: RetailChatState):
    agent = NLPSQLAgent()
    
    last_msg = state["messages"][-1]
    last_question = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    result = agent.ask(last_question)
    df = result.get("result")

    table_records = df.to_dict(orient="records") if df is not None else []
    state["table"] = table_records  # ensure state always has table

    return {
        "sql": result.get("sql", ""),
        "table": table_records,
        "preview": table_records[:5],  # optional
        "messages": state["messages"]
    }

def insights_node(state: RetailChatState):
    table_records = state.get("table", [])
    df = pd.DataFrame(table_records)

    if df.empty:
        insights_text = "No data available to generate insights."
    else:
        resp = generate_insights(df)
        insights_text = resp.content if hasattr(resp, "content") else str(resp)

    state["insights"] = insights_text
    state["messages"].append(AIMessage(content=insights_text))
    
    return {"insights": insights_text, "messages": state["messages"], "table": state["table"]}

def final_answer_node(state: RetailChatState):
    """
    Generate concise answer for user, keeping multi-turn context.
    """
    # Latest user question
    last_question = state["messages"][-1].content

    # SQL results & insights
    table_json = pd.DataFrame(state.get("table", [])).to_json(orient="records")
    insights_text = state.get("insights", "")

    # Build prompt for LLM — internal context only
    prompt = f"""
You are a Retail Data Analyst assistant.
Mode: {state.get('mode', 'qa')}

Conversation History: {state['messages']}
Latest Question: {last_question}

SQL Results: {table_json}
Insights: {insights_text}

Task: Answer the latest question concisely in natural language.
Do NOT include SQL or full tables. Format like:
"The revenue from orders with promotions is $53,588,435.0."
"""
    response = llm.invoke(prompt)
    answer_text = response.content if hasattr(response, "content") else str(response)

    # Save AI answer for context in future turns
    state["messages"].append(AIMessage(content=answer_text))

    # Return concise answer
    return {"answer": answer_text, "messages": state["messages"], "table": state.get("table", [])}



# -------------------------------
# Graph
# -------------------------------
checkpointer = InMemorySaver()
graph = StateGraph(RetailChatState)

graph.add_node("user_input", user_input_node)
graph.add_node("nlp_sql", nlp_sql_node)
graph.add_node("insights", insights_node)
graph.add_node("final_answer", final_answer_node)

graph.add_edge(START, "user_input")
graph.add_edge("user_input", "nlp_sql")
graph.add_edge("nlp_sql", "insights")
graph.add_edge("insights", "final_answer")
graph.add_edge("final_answer", END)

chatbot = graph.compile(checkpointer=checkpointer)

state = {
    "messages": [],
    "mode": "qa",
    "question": "Show me list of the products category and size"
}
config = {"configurable": {"thread_id": "retail_thread"}}

# First turn
result = chatbot.invoke(state, config=config)
print("---------------------------------------------------------------")
print(f' AI : {result['messages'][-1].content}')


# Second turn
print("-----------------------------------------------------------------")
state["question"] = "Show top 3 sizes by total sales.?"
result = chatbot.invoke(state, config=config)
print(f' AI : {result['messages'][-1].content}')
