# full_fixed.py
import streamlit as st
import pandas as pd
import pygwalker as pyg
from streamlit_chat import message
import plotly.express as px
import plotly.io as pio
import json
import os
import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Text, DateTime
from sqlalchemy.exc import SQLAlchemyError
from datetime import datetime

# -----------------------
# Config / Constants
# -----------------------
load_dotenv()
KANARIES_API_KEY = os.getenv("KANARIES_API_KEY")  # optional

DATA_TABLE = "uploaded_data"         # table name used for uploaded dataset
GRAPH_TABLE = "graph_history"        # table that stores saved charts
MAX_ROWS_SAMPLE = 100_000            # sample used for Pygwalker and plotting
MAX_PLOT_POINTS = 100_000           # max points to attempt to plot

DB_FILE = "data_storage.db"
engine = create_engine(f"sqlite:///{DB_FILE}", connect_args={"check_same_thread": False})
metadata = MetaData()

# Graph history with dataset provenance
graph_history_table = Table(
    GRAPH_TABLE, metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("chart_type", String, nullable=False),
    Column("title", String),
    Column("fig_json", Text, nullable=False),
    Column("dataset_table", String, default=DATA_TABLE),
    Column("created_at", DateTime, default=datetime.utcnow)
)

metadata.create_all(engine)

# -----------------------
# Utility helpers
# -----------------------
def safe_read_uploaded(file_obj, filename):
    """Read uploaded file into a DataFrame with safe fallbacks."""
    ext = filename.split(".")[-1].lower()
    if ext == "csv":
        try:
            # Try to read normally first (fast for many files)
            df = pd.read_csv(file_obj)
            return df
        except Exception:
            # fallback to chunk reading for huge files
            try:
                chunks = []
                file_obj.seek(0)
                for chunk in pd.read_csv(file_obj, chunksize=200_000, low_memory=False):
                    chunks.append(chunk)
                df = pd.concat(chunks, ignore_index=True)
                return df
            except Exception as e:
                raise RuntimeError(f"CSV read error: {e}")
    elif ext in ("xlsx", "xls", "xlsm"):
        try:
            df = pd.read_excel(file_obj)
            return df
        except Exception as e:
            raise RuntimeError(f"Excel read error: {e}")
    elif ext == "json":
        try:
            df = pd.read_json(file_obj, lines=True)
            return df
        except ValueError:
            try:
                file_obj.seek(0)
                df = pd.read_json(file_obj)
                return df
            except Exception as e:
                raise RuntimeError(f"JSON read error: {e}")
    else:
        raise RuntimeError("Unsupported file type. Allowed: csv, xlsx, xls, json")

def sample_for_eda(df, n=MAX_ROWS_SAMPLE):
    if df is None or df.shape[0] == 0:
        return df
    if df.shape[0] <= n:
        return df.copy()
    return df.sample(n=n, random_state=42)

def save_df_to_db(df, table_name=DATA_TABLE):
    try:
        df.to_sql(table_name, con=engine, if_exists="replace", index=False)
    except Exception as e:
        raise RuntimeError(f"Failed to save dataframe to DB: {e}")

def insert_graph_record(chart_type, title, fig):
    """Serialize figure to JSON and insert into graph_history table."""
    try:
        fig_json = json.dumps(fig, cls=pio.utils.PlotlyJSONEncoder)
        with engine.begin() as conn:
            conn.execute(
                graph_history_table.insert().values(
                    chart_type=chart_type,
                    title=title,
                    fig_json=fig_json,
                    dataset_table=DATA_TABLE,
                    created_at=datetime.utcnow()
                )
            )
    except Exception as e:
        raise RuntimeError(f"Failed to save graph history: {e}")

def read_graphs_from_db():
    try:
        with engine.connect() as conn:
            rows = conn.execute(graph_history_table.select()).mappings().all()
        return rows
    except SQLAlchemyError as e:
        return []

def pretty_insights_from_kanaries(df):
    """Call Kanaries API if key present. Return safe string result or empty string."""
    if not KANARIES_API_KEY:
        return ""
    try:
        preview = df.sample(n=min(100, len(df)), random_state=42).to_dict(orient="records")
        payload = {"data_preview": preview}
        headers = {"Authorization": f"Bearer {KANARIES_API_KEY}"}
        resp = requests.post("https://api.kanaries.net/v1/eda", json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        insights = data.get("insights") or data.get("result") or str(data)
        return str(insights)
    except Exception as e:
        return f"⚠ Kanaries request failed: {e}"

# -----------------------
# Session state initialization
# -----------------------
if "page" not in st.session_state:
    st.session_state.page = "Upload Data"

if "data_df" not in st.session_state:
    st.session_state.data_df = None

if "data_sample" not in st.session_state:
    st.session_state.data_sample = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "last_fig" not in st.session_state:
    st.session_state.last_fig = None

# -----------------------
# Streamlit UI setup
# -----------------------
st.set_page_config(page_title="AI-Powered EDA Dashboard (Fixed)", layout="wide")
st.title("📊 AI-Powered EDA Dashboard — Robust version")

# Navigation (persisted)
st.sidebar.header("Navigation")
st.session_state.page = st.sidebar.radio(
    "Go to",
    ["Upload Data", "Dashboard & Chatbox", "Graph History"],
    index=["Upload Data", "Dashboard & Chatbox", "Graph History"].index(st.session_state.page)
)
page = st.session_state.page

# Try to load persisted dataset from DB if session empty
if st.session_state.data_df is None:
    try:
        df_persist = pd.read_sql(f"SELECT * FROM {DATA_TABLE}", con=engine)
        st.session_state.data_df = df_persist
        st.session_state.data_sample = sample_for_eda(df_persist)
    except Exception:
        st.session_state.data_df = None
        st.session_state.data_sample = None

# -----------------------
# Upload page
# -----------------------
if page == "Upload Data":
    st.subheader("Upload dataset (CSV / Excel / JSON). Large files supported.")
    uploaded_file = st.file_uploader("Choose a file to upload", type=["csv", "xlsx", "xls", "json"])
    if uploaded_file is not None:
        try:
            with st.spinner("Reading file..."):
                df = safe_read_uploaded(uploaded_file, uploaded_file.name)
                if df is None or df.shape[0] == 0:
                    st.error("Uploaded file read but appears empty.")
                else:
                    # Save to DB
                    save_df_to_db(df, DATA_TABLE)
                    st.session_state.data_df = df
                    st.session_state.data_sample = sample_for_eda(df)
                    st.success(f"Saved {uploaded_file.name} to database table '{DATA_TABLE}' ({df.shape[0]} rows, {df.shape[1]} cols).")
                    st.dataframe(df.head(10))
        except Exception as e:
            st.error(f"Upload failed: {e}")

# -----------------------
# Dashboard & Chatbox page
# -----------------------
elif page == "Dashboard & Chatbox":
    if st.session_state.data_df is None:
        st.warning("No dataset loaded yet. Please upload one on the Upload Data page.")
    else:
        df = st.session_state.data_df
        df_sample = st.session_state.data_sample

        left_col, right_col = st.columns([3, 1])

        # Left: Pygwalker + last fig preview
        with left_col:
            st.subheader("Interactive EDA (Pygwalker) — sampled data")
            if df_sample is not None and df_sample.shape[0] > 0:
                try:
                    pyg.walk(df_sample, env="Streamlit")
                except Exception as e:
                    st.info(f"Pygwalker unavailable: {e}")
            else:
                st.info("No sample available for Pygwalker.")

            st.markdown("---")
            st.subheader("Last generated chart (if any)")
            if st.session_state.last_fig is not None:
                st.plotly_chart(st.session_state.last_fig, use_container_width=True)
            else:
                st.info("No chart generated yet.")

        # Right: Chatbox (use form to avoid reruns on each keystroke)
        with right_col:
            st.subheader("💬 Offline Chatbox (rule-based)")
            st.markdown("Try: 'trend over time', 'bar of X by Y', 'top 5'")

            with st.form("chat_form", clear_on_submit=True):
                user_input = st.text_input("Ask for a chart or insight (press Submit)", placeholder="e.g. trend over time")
                submitted = st.form_submit_button("Submit")

            if submitted and user_input:
                user_text = user_input.strip()
                st.session_state.chat_history.append(("user", user_text))

                # Prepare for plotting
                numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
                date_like_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or "date" in c.lower() or "time" in c.lower()]
                # include object cols as potential date strings
                if not date_like_cols:
                    # try to detect object columns that parse to datetime (sample-based)
                    for c in df.select_dtypes(include=["object"]).columns:
                        sample = df[c].dropna().astype(str).head(50)
                        try:
                            pd.to_datetime(sample, errors="raise")
                            date_like_cols.append(c)
                        except Exception:
                            pass

                cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

                fig = None
                chart_type = None
                response = "AI Response: "

                try:
                    # simple NL heuristics
                    lower = user_text.lower()

                    # TREND / LINE
                    if "trend" in lower or "over time" in lower or ("time" in lower and "trend" in lower):
                        if numeric_cols and date_like_cols:
                            xcol = date_like_cols[0]
                            ycol = numeric_cols[0]
                            # ensure datetime
                            try:
                                df[xcol] = pd.to_datetime(df[xcol], errors="coerce")
                            except Exception:
                                pass
                            df_plot = df.dropna(subset=[xcol, ycol]).sample(n=min(MAX_PLOT_POINTS, len(df)), random_state=42)
                            fig = px.line(df_plot, x=xcol, y=ycol, title=f"{ycol} over {xcol}")
                            fig.update_layout(xaxis=dict(rangeslider=dict(visible=False)))
                            chart_type = "line"
                            response += f"Showing trend of *{ycol}* over *{xcol}*."
                        else:
                            response += "No suitable numeric/date columns found for trend."

                    # BAR
                    elif "bar" in lower or "by" in lower:
                        # try to pick categorical + numeric
                        if cat_cols and numeric_cols:
                            xcol = cat_cols[0]
                            ycol = numeric_cols[0]
                            df_plot = df.groupby(xcol)[ycol].sum().reset_index().head(MAX_PLOT_POINTS)
                            fig = px.bar(df_plot, x=xcol, y=ycol, title=f"{ycol} by {xcol}")
                            chart_type = "bar"
                            response += f"Showing bar chart of *{ycol}* by *{xcol}*."
                        else:
                            response += "No suitable categorical/numeric columns found for bar chart."

                    # TOP N
                    elif "top" in lower or "highest" in lower:
                        # try to parse "top N" from text
                        import re
                        m = re.search(r"top\s+(\d+)", lower)
                        n = int(m.group(1)) if m else 5
                        if cat_cols and numeric_cols:
                            xcol = cat_cols[0]
                            ycol = numeric_cols[0]
                            topn = df.groupby(xcol)[ycol].sum().nlargest(n).reset_index()
                            fig = px.bar(topn, x=xcol, y=ycol, title=f"Top {n} {xcol} by {ycol}")
                            chart_type = "bar"
                            response += f"Showing top {n} {xcol} by {ycol}."
                        else:
                            response += "No suitable categorical/numeric columns found for top analysis."

                    else:
                        response += "Command not recognized. Try 'trend over time', 'bar', or 'top 5'."

                    # Kanaries insights (optional, safe)
                    kan_text = ""
                    if KANARIES_API_KEY:
                        try:
                            kan_text = pretty_insights_from_kanaries(df)
                            if kan_text:
                                response += "\n\nKanaries insights:\n" + kan_text
                        except Exception:
                            # never crash the app for Kanaries errors
                            pass

                    # If we built a figure, render and save
                    if fig is not None:
                        st.session_state.last_fig = fig
                        # display in left column area by setting last_fig; also display here
                        left_col.plotly_chart(fig, use_container_width=True)

                        # save to DB (with chart_type and title)
                        try:
                            title = fig.layout.title.text if fig.layout.title else "Untitled"
                            insert_graph_record(chart_type or "unknown", title, fig)
                            response += "\n\nChart saved to history."
                        except Exception as e:
                            response += f"\n\nWarning: failed to save chart: {e}"

                except Exception as e:
                    response += f"\n\nError while processing your request: {e}"

                st.session_state.chat_history.append(("bot", response))

            # show chat history
            for i, (who, text) in enumerate(reversed(st.session_state.chat_history[-50:])):
                if who == "user":
                    message(text, is_user=True, key=f"user_{i}")
                else:
                    message(text, is_user=False, key=f"bot_{i}")

# -----------------------
# Graph History page
# -----------------------
elif page == "Graph History":
    st.subheader("📈 Graph History")
    rows = read_graphs_from_db()
    if not rows:
        st.info("No graphs saved yet.")
    else:
        for r in rows[::-1]:
            try:
                fig = pio.from_json(r["fig_json"])
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"ID {r['id']} — {r['chart_type']} — {r.get('title') or 'Untitled'} — saved at {r.get('created_at')}")
            except Exception:
                st.write(f"Could not render graph ID {r.get('id')}")
