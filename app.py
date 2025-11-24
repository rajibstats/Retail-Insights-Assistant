import streamlit as st
from backend import RetailAssistant
from langchain_core.messages import HumanMessage, AIMessage

# -----------------------
# Initialize assistant
# -----------------------
if "assistant" not in st.session_state:
    st.session_state.assistant = RetailAssistant()

if "messages" not in st.session_state:
    st.session_state.messages = []

st.set_page_config(page_title="Retail Chatbot", layout="wide")
st.title("🛍️ Retail Insights Chatbot")

# -----------------------
# Sidebar: Mode & Exit
# -----------------------
with st.sidebar:
    st.subheader("Settings")
    mode = st.radio("Select Mode", ("Q&A", "Summarize"))
    if st.button("Exit Chat"):
        st.session_state.messages = []
        st.success("Chat cleared!")

# -----------------------
# Input box
# -----------------------
question = st.text_input("Type your message here...", key="user_input")

if st.button("Send") and question.strip() != "":
    mode_backend = "qa" if mode == "Q&A" else "summarize"
    result = st.session_state.assistant.query(
        question=question,
        mode=mode_backend,
        messages=st.session_state.messages
    )

    # Append only final answer messages to conversation
    st.session_state.messages = result["messages"]

# -----------------------
# Chat messages display
# -----------------------
st.markdown("### Chat")

# Custom CSS for bigger font
st.markdown(
    """
    <style>
    .user-msg { text-align:right; background-color:#DCF8C6; padding:10px; border-radius:10px; margin:5px; font-size:18px; }
    .ai-msg { text-align:left; background-color:#F1F0F0; padding:10px; border-radius:10px; margin:5px; font-size:18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        st.markdown(f"<div class='user-msg'>{msg.content}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='ai-msg'>{msg.content}</div>", unsafe_allow_html=True)
