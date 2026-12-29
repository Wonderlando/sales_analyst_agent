"""Streamlit UI: chat with the agent."""

import streamlit as st

from agent.loop import run_agent


def show(role: str, text: str) -> None:
    # Streamlit renders text between two dollar signs as LaTeX.
    st.chat_message(role).markdown(text.replace("$", r"\$"))


st.title("Agent")
history = st.session_state.setdefault("history", [])

if st.button("New chat"):
    history.clear()

for message in history:
    show(message["role"], message["content"])

if question := st.chat_input("Ask a question"):
    show("user", question)
    with st.spinner("Thinking..."):
        answer = run_agent(question, history)
    show("assistant", answer)
    history += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
