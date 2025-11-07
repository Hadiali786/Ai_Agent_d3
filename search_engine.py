import os
import re
import requests
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from duckduckgo_search import DDGS

# --------------------------------------------------------
# Load environment variables
# --------------------------------------------------------
load_dotenv()

# Streamlit page setup
st.set_page_config(
    page_title="Mini ReAct Agent",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------------
# Header Section
# --------------------------------------------------------
st.markdown("""
<h1 style='text-align:center; color:#1E3A8A;'>🤖 Mini ReAct Agent</h1>
<h4 style='text-align:center; color:#475569;'>Think ➜ Act ➜ Observe ➜ Conclude</h4>
""", unsafe_allow_html=True)

st.divider()

# Sidebar Settings
st.sidebar.markdown("## ⚙️ Configuration")
api_key = st.sidebar.text_input("Groq API Key", type="password") or os.getenv("GROQ_API_KEY", "")
model_name = st.sidebar.selectbox("Model", ["llama-3.1-8b-instant", "qwen/qwen3-32b"], index=0)
max_steps = st.sidebar.slider("Max reasoning steps", 1, 6, 3)

# Sidebar Tool Legend
st.sidebar.markdown("---")
st.sidebar.markdown("### 🧩 Tool Legend")
st.sidebar.markdown("""
- 🦆 **DuckDuckGo** — Web content  
- 🌐 **GDELT** — Global news data  
- 📚 **Semantic Scholar** — Research papers
""")
st.sidebar.markdown("---")
st.sidebar.caption("Developed for academic demonstration purposes.")

# --------------------------------------------------------
# Description Section
# --------------------------------------------------------
st.markdown("""
<div style="background-color:#F1F5F9; padding:15px; border-radius:10px;">
<p style="color:#334155; font-size:16px;">
This intelligent assistant uses <b>ReAct reasoning</b> — a method where the AI alternates between
<b>thinking</b>, <b>acting</b>, and <b>observing</b> — to find information using three open-data tools:
🦆 <b>DuckDuckGo</b> for the web, 🌐 <b>GDELT</b> for news, and 📚 <b>Semantic Scholar</b> for academic content.
</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# TOOL FUNCTIONS — Free APIs Only
# --------------------------------------------------------

# 🦆 DuckDuckGo Web Search
def tool_duckduckgo(query, k=4):
    try:
        with DDGS() as ddg:
            results = ddg.text(query, region="us-en", max_results=k)
            if not results:
                return "No web results found."
            lines = []
            for r in results:
                title, link, body = r.get("title", ""), r.get("href", ""), r.get("body", "")
                lines.append(f"🦆 **{title}**  \n🔗 {link}  \n{body}")
            return "\n\n".join(lines)
    except Exception as e:
        return f"DuckDuckGo error: {e}"

# 🌐 GDELT News Search
def tool_gdelt_news(query):
    try:
        url = f"https://api.gdeltproject.org/api/v2/doc/doc?query={query}&mode=ArtList&maxrecords=3&format=json"
        res = requests.get(url).json()
        articles = res.get("articles", [])
        if not articles:
            return "No news found."
        lines = [
            f"🌐 **{a.get('title','(No Title)')}** ({a.get('sourceDomain','Unknown')})  \n🔗 {a.get('url','')}"
            for a in articles
        ]
        return "\n\n".join(lines)
    except Exception as e:
        return f"GDELT error: {e}"

# 📚 Semantic Scholar Academic Papers
def tool_semantic_scholar(query):
    try:
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={query}&limit=1&fields=title,abstract,url"
        res = requests.get(url).json()
        papers = res.get("data", [])
        if not papers:
            return "No academic paper found."
        p = papers[0]
        title = p.get("title", "Untitled")
        abstract = p.get("abstract", "No abstract available.")[:400]
        link = p.get("url", "")
        return f"📚 **{title}**  \n{abstract}\n🔗 {link}"
    except Exception as e:
        return f"Semantic Scholar error: {e}"

# --------------------------------------------------------
# SYSTEM PROMPT
# --------------------------------------------------------
SYSTEM_PROMPT = """
You are a helpful research assistant with access to 3 tools:
1) DuckDuckGo (Web)
2) GDELT (News)
3) SemanticScholar (Academic Papers)

Follow this reasoning format exactly:

Thought: what you will do next,
Action: which tool to use (DuckDuckGo or GDELT or SemanticScholar),
Action Input: search phrase,
(Then you get an observation with the tool result.)

Repeat this loop until you can answer.
When ready, write:
Final Answer: <your short, clear answer in English>
"""

ACTION_RE = re.compile(r"^Action:\s*(DuckDuckGo|GDELT|SemanticScholar)", re.I)
INPUT_RE = re.compile(r"^Action Input:\s*(.*)", re.I)

# --------------------------------------------------------
# Mini ReAct Agent
# --------------------------------------------------------
def mini_agent(client, model, question, max_iters=3):
    transcript = [f"User Question: {question}"]
    observation = None

    for step in range(1, max_iters + 1):
        convo = SYSTEM_PROMPT + "\n" + "\n".join(transcript)
        if observation:
            convo += f"\nObservation: {observation}"

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": convo},
            ],
            temperature=0.2,
            max_tokens=900,
        )

        text = resp.choices[0].message.content or ""
        with st.expander(f"🧠 Step {step}", expanded=False):
            st.markdown(text)

        if "Final Answer:" in text:
            return text.split("Final Answer:", 1)[1].strip()

        action, action_input = None, None
        for line in text.splitlines():
            if ACTION_RE.match(line):
                action = ACTION_RE.match(line).group(1).title()
            if INPUT_RE.match(line):
                action_input = INPUT_RE.match(line).group(1).strip()

        if not action or not action_input:
            return "Could not interpret reasoning step."

        # Choose tool based on LLM output
        if action == "Duckduckgo":
            observation = tool_duckduckgo(action_input)
        elif action == "Gdelt":
            observation = tool_gdelt_news(action_input)
        elif action == "Semanticscholar":
            observation = tool_semantic_scholar(action_input)
        else:
            observation = f"Unknown tool: {action}"

        transcript.extend([
            f"Thought: I will use {action}.",
            f"Action: {action}",
            f"Action Input: {action_input}",
            f"Observation: {observation}"
        ])

    # If max steps reached, summarize
    summary = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Summarize briefly in English."},
            {"role": "user", "content": "\n".join(transcript)},
        ],
        temperature=0.2,
        max_tokens=650,
    )
    return summary.choices[0].message.content

# --------------------------------------------------------
# Chat Input Section
# --------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
query = st.chat_input("💬 Ask a question related to web, news, or research...")

if query:
    st.chat_message("user").write(query)

    if not api_key:
        st.error("🚨 Please add your GROQ_API_KEY in sidebar or .env file to continue.")
    else:
        client = Groq(api_key=api_key)
        with st.spinner("💡 Analyzing and reasoning..."):
            answer = mini_agent(client, model=model_name, question=query, max_iters=max_steps)
        st.chat_message("assistant").markdown(f"✅ **Answer:** {answer}")

# --------------------------------------------------------
# Footer
# --------------------------------------------------------
st.markdown("""
<hr>
<p style='text-align:center; color:#94A3B8;'>
Data Sources: DuckDuckGo • GDELT • Semantic Scholar
</p>
""", unsafe_allow_html=True)
