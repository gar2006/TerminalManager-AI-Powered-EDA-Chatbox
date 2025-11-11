import streamlit as st
import pandas as pd
import pygwalker as pyg
from streamlit_chat import message
import plotly.express as px

# -----------------------
# App Setup
# -----------------------
st.set_page_config(page_title="AI-Powered EDA Dashboard", layout="wide")
st.title("📊 AI-Powered EDA Dashboard with Chat & Graphic Walker")

# -----------------------
# Sidebar Navigation
# -----------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Upload Data", "Dashboard & Chatbox"])

# -----------------------
# Upload Page
# -----------------------
if page == "Upload Data":
    st.subheader("Upload Your Dataset (Large files supported)")
    uploaded_file = st.file_uploader(
        "Choose a file", 
        type=["csv", "xlsx", "xls", "xlsm", "json"],
        accept_multiple_files=False
    )

    if uploaded_file:
        file_type = uploaded_file.name.split('.')[-1].lower()
        try:
            # Chunked reading for CSV
            if file_type == "csv":
                chunk_size = 500_000
                chunks = []
                for chunk in pd.read_csv(uploaded_file, chunksize=chunk_size, low_memory=False):
                    chunks.append(chunk)
                df = pd.concat(chunks, ignore_index=True)
            elif file_type in ["xlsx", "xls", "xlsm"]:
                df = pd.read_excel(uploaded_file)
            elif file_type == "json":
                df = pd.read_json(uploaded_file, lines=True)
            else:
                st.error("Unsupported file type!")
                df = None

            if df is not None:
                st.session_state["data_df"] = df

                # Automatically sample if dataset is huge for Pygwalker
                MAX_ROWS_SAMPLE = 100_000
                if df.shape[0] > MAX_ROWS_SAMPLE:
                    st.session_state["data_sample"] = df.sample(n=MAX_ROWS_SAMPLE, random_state=42)
                    st.warning(f"⚠️ Dataset has {df.shape[0]} rows. Using a sample of {MAX_ROWS_SAMPLE} rows for Pygwalker.")
                else:
                    st.session_state["data_sample"] = df

                st.success(f"✅ {uploaded_file.name} uploaded successfully! ({df.shape[0]} rows, {df.shape[1]} columns)")
                st.dataframe(df.head())

        except Exception as e:
            st.error(f"❌ Error reading file: {e}")

# -----------------------
# Dashboard & Chatbox Page
# -----------------------
elif page == "Dashboard & Chatbox":
    if "data_df" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first.")
    else:
        df = st.session_state["data_df"]
        df_sample = st.session_state["data_sample"]

        col1, col2 = st.columns([3, 1])

        # -----------------------
        # Left Column: Pygwalker (Sampled)
        # -----------------------
        with col1:
            st.subheader("Interactive EDA with Graphic Walker (Sampled Data)")
            pyg.walk(df_sample, env="Streamlit")

        # -----------------------
        # Right Column: AI Chatbox (Full Data Analysis)
        # -----------------------
        with col2:
            st.subheader("💬 AI Chatbox")

            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []

            user_input = st.text_input("Ask for a chart or insight:", key="chat_input")

            if user_input:
                response = "AI Response: "
                user_input_lower = user_input.lower()
                MAX_PLOT_POINTS = 100_000  # maximum points for Plotly charts

                # -----------------------
                # Trend / Line chart
                # -----------------------
                if "trend" in user_input_lower or "over time" in user_input_lower:
                    numeric_cols = df.select_dtypes(include='number').columns.tolist()
                    date_cols = df.select_dtypes(include=['datetime', 'object']).columns.tolist()
                    if date_cols and numeric_cols:
                        try:
                            df[date_cols[0]] = pd.to_datetime(df[date_cols[0]])
                        except:
                            pass

                        # Sample if too many points
                        if df.shape[0] > MAX_PLOT_POINTS:
                            df_plot = df.sample(n=MAX_PLOT_POINTS, random_state=42)
                            response += f"⚠️ Dataset too large, plotting a random sample of {MAX_PLOT_POINTS} rows."
                        else:
                            df_plot = df

                        fig = px.line(df_plot, x=date_cols[0], y=numeric_cols[0],
                                      title=f"{numeric_cols[0]} over {date_cols[0]}")
                        col1.plotly_chart(fig, use_container_width=True)
                        response += f" Showing line chart of {numeric_cols[0]} over {date_cols[0]}"
                    else:
                        response += "No suitable numeric/date columns found."

                # -----------------------
                # Bar chart
                # -----------------------
                elif "bar" in user_input_lower:
                    numeric_cols = df.select_dtypes(include='number').columns.tolist()
                    cat_cols = df.select_dtypes(include='object').columns.tolist()
                    if numeric_cols and cat_cols:
                        # Aggregate by category to reduce points
                        df_plot = df.groupby(cat_cols[0])[numeric_cols[0]].sum().reset_index()
                        if df_plot.shape[0] > MAX_PLOT_POINTS:
                            df_plot = df_plot.head(MAX_PLOT_POINTS)
                            response += f"⚠️ Aggregated to first {MAX_PLOT_POINTS} categories."
                        fig = px.bar(df_plot, x=cat_cols[0], y=numeric_cols[0],
                                     title=f"{numeric_cols[0]} by {cat_cols[0]}")
                        col1.plotly_chart(fig, use_container_width=True)
                        response += f" Showing bar chart of {numeric_cols[0]} by {cat_cols[0]}"
                    else:
                        response += "No suitable numeric/categorical columns found."

                # -----------------------
                # Top 5 / Highest
                # -----------------------
                elif "top" in user_input_lower or "highest" in user_input_lower:
                    numeric_cols = df.select_dtypes(include='number').columns.tolist()
                    cat_cols = df.select_dtypes(include='object').columns.tolist()
                    if numeric_cols and cat_cols:
                        top5 = df.groupby(cat_cols[0])[numeric_cols[0]].sum().sort_values(ascending=False).head(5)
                        response += f"Top 5 {cat_cols[0]} by {numeric_cols[0]}:\n{top5.to_dict()}"
                    else:
                        response += "No suitable columns found for top analysis."

                else:
                    response += "Command not recognized. Try 'trend over time', 'bar chart', or 'top 5'."

                st.session_state.chat_history.append((user_input, response))

            # Display chat history
            for user_msg, bot_msg in st.session_state.chat_history:
                message(user_msg, is_user=True)
                message(bot_msg, is_user=False)
