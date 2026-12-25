"""Streamlit UI: chat with the sales analyst agent."""

import altair as alt
import pandas as pd
import streamlit as st

from agent.loop import run_agent

# Colorblind-safe in this order. Used in order, never repeated.
LIGHT_COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
DARK_COLORS = [
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
]


def build_chart(chart: dict, colors: list[str]) -> alt.LayerChart | alt.Chart:
    data = pd.DataFrame(chart["data"])
    x, series, metric = chart["x"], chart["series"], chart["metric"]
    names = sorted(data[series].unique()) if series else []
    dollar = "$" if metric == "revenue" else ""

    color = alt.value(colors[0])
    if series:
        scale = alt.Scale(domain=names, range=colors[: len(names)])
        color = alt.Color(series, type="nominal", scale=scale, title=None).legend(orient="top")
    value = {"field": metric, "type": "quantitative", "title": metric.capitalize()}
    value_axis = alt.Axis(format=f"{dollar}~s", tickCount=6)
    tooltip = [alt.Tooltip(c, type="nominal") for c in [x, series] if c]
    tooltip.append(alt.Tooltip(**value, format=f"{dollar},.0f"))

    if chart["chart_type"] == "bar":
        order = list(data[x].unique())
        step = 18 if series else 28  # per bar
        bars = (
            alt.Chart(data, height=alt.Step(step))
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                y=alt.Y(x, type="nominal", sort=order, title=None).scale(paddingInner=0.25),
                x=alt.X(**value, axis=value_axis),
                color=color,
                tooltip=tooltip,
            )
        )
        if series:
            offset = alt.YOffset(series, type="nominal", sort=names).scale(paddingInner=0.15)
            bars = bars.encode(yOffset=offset)
        return bars

    time = alt.X(x, type="ordinal", title=None, axis=alt.Axis(labelAngle=0))
    if x == "month":
        time = alt.X(x, type="temporal", title=None, axis=alt.Axis(format="%b %Y", tickCount=6))
        data[x] = pd.to_datetime(data[x])
        tooltip[0] = alt.Tooltip(x, type="temporal", format="%b %Y")
    lines = (
        alt.Chart(data, height=320)
        .mark_line(strokeWidth=2)
        .encode(
            x=time,
            y=alt.Y(**value, axis=value_axis),
            color=color,
        )
    )
    hover = alt.selection_point(on="pointerover", nearest=True, empty=False)
    points = (
        lines.mark_point(size=64, filled=True)
        .encode(opacity=alt.condition(hover, alt.value(1), alt.value(0)), tooltip=tooltip)
        .add_params(hover)
    )
    return lines + points


def show_chart(chart: dict) -> None:
    st.markdown(f"**{chart['title']}**")
    details = [*chart["filters"].values(), f"{chart['start_date']} to {chart['end_date']}"]
    st.caption(" · ".join([*details, chart["note"]] if chart["note"] else details))
    colors = DARK_COLORS if st.context.theme.type == "dark" else LIGHT_COLORS
    st.altair_chart(build_chart(chart, colors))
    with st.expander("View data"):
        st.dataframe(chart["data"], hide_index=True)


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        # Streamlit renders text between two dollar signs as LaTeX.
        st.markdown(message["content"].replace("$", r"\$"))
        for chart in message.get("charts", []):
            show_chart(chart)


st.title("Sales Analyst")
chat = st.session_state.setdefault("chat", [])

if st.button("New chat"):
    chat.clear()

for message in chat:
    show(message)

if question := st.chat_input("Ask about sales"):
    asked = {"role": "user", "content": question}
    show(asked)
    with st.spinner("Analyzing..."):
        history = [{"role": m["role"], "content": m["content"]} for m in chat]
        answer = run_agent(question, history)
    answered = {"role": "assistant", "content": answer.text, "charts": answer.charts}
    show(answered)
    chat += [asked, answered]
