import os
import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from dotenv import load_dotenv
import google.generativeai as genai
from fpdf import FPDF  

# === Load API Key ===
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    st.error("❌ GOOGLE_API_KEY not found in .env file. Please add it before running.")
    st.stop()
genai.configure(api_key=api_key)

# === Page Config ===
st.set_page_config(page_title="📊 Demand Forecasting & AI Insights", layout="wide")
st.title("📊 Demand Forecasting Dashboard with AI Insights")

@st.cache_data(show_spinner=False)
def fit_arima(train_series, order):
    model = ARIMA(train_series, order=order)
    return model.fit()

def highlight_forecast_row(row):
    return ["background-color: lightgreen"] * len(row)

# === Initialize Session State ===
if "proceed_forecasting" not in st.session_state:
    st.session_state.proceed_forecasting = False
if "generate_report" not in st.session_state:
    st.session_state.generate_report = False
if "forecast_df" not in st.session_state:
    st.session_state.forecast_df = None
if "last_actual" not in st.session_state:
    st.session_state.last_actual = None
if "last_forecast_value" not in st.session_state:
    st.session_state.last_forecast_value = None
if "growth" not in st.session_state:
    st.session_state.growth = None
if "insight_paragraph" not in st.session_state:
    st.session_state.insight_paragraph = ""

# === File Upload ===
uploaded_file = st.file_uploader("📂 Upload your sales dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        # Identify Date Column
        date_col = None
        for col in df.columns:
            if "date" in col.lower():
                date_col = col
                break
        if date_col is None:
            st.error("❌ No date column found. Please ensure dataset has a date column.")
            st.stop()

        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
        df = df.groupby(df.index).sum(numeric_only=True)

        # Identify Sales Column
        sales_col = None
        for col in df.columns:
            if "sale" in col.lower() or "revenue" in col.lower() or "price" in col.lower():
                sales_col = col
                break
        if sales_col is None:
            st.error("❌ No sales column found. Please ensure dataset has 'sales', 'price' or 'revenue' column.")
            st.stop()

        df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce")
        df = df.dropna(subset=[sales_col])
        if df.empty:
            st.error("❌ After cleaning, no numeric rows remain in the sales column.")
            st.stop()

        # Log & Smooth
        df['sales_log'] = np.log(df[sales_col].clip(lower=1))
        df['sales_smooth'] = df['sales_log'].rolling(window=3, min_periods=1).mean()

        # === Forecast Horizon Input ===
        st.subheader("📈 Forecasting - ARIMA")
        forecast_steps = st.number_input("Enter forecast horizon (days)", min_value=1, max_value=365, value=30, step=1)
        forecast_steps = int(forecast_steps)

        # === Proceed button (saves state) ===
        if st.button("➡️ Proceed with Forecasting"):
            st.session_state.proceed_forecasting = True

        # === Forecasting Section ===
        if st.session_state.proceed_forecasting:
            # Model fit
            arima_order = (5, 1, 0)
            model_fit = fit_arima(df['sales_smooth'], arima_order)

            forecast_log = model_fit.forecast(steps=forecast_steps)
            forecast = np.exp(forecast_log).astype(float)

            forecast_index = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1),
                                           periods=forecast_steps, freq="D")
            forecast_df = pd.DataFrame({"Forecasted Sales": forecast}, index=forecast_index)

            st.session_state.forecast_df = forecast_df
            st.session_state.last_actual = df[sales_col].iloc[-1]
            st.session_state.last_forecast_value = forecast_df["Forecasted Sales"].iloc[-1]
            st.session_state.growth = (
                (st.session_state.last_forecast_value - st.session_state.last_actual) 
                / max(st.session_state.last_actual, 1e-9) * 100
            )

            # Chart
            st.markdown("### 📈 Chart: Forecasted Sales")
            st.line_chart(forecast_df)

            # Table
            st.markdown("### 📌 Forecasted Sales Table")
            styled_display = forecast_df.style.format("{:,.2f}").apply(highlight_forecast_row, axis=1)
            st.dataframe(styled_display, use_container_width=True)

            # CSV Download
            csv_bytes = forecast_df.reset_index().rename(columns={"index": "Date"}).to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Forecasted Sales CSV", data=csv_bytes, file_name="forecasted_sales.csv", mime="text/csv")

            # === Insights Section ===
            st.subheader("💡 Generated Business Insights")

            prompt = f"""
            The last observed sales is {st.session_state.last_actual:.2f}, 
            forecasted sales after {forecast_steps} days is {st.session_state.last_forecast_value:.2f}.
            That's a {st.session_state.growth:.2f}% change.
            Generate only a short paragraph summarizing the trend (no bullet points).
            """

            model_ai = genai.GenerativeModel("gemini-1.5-flash")
            response = model_ai.generate_content(prompt)
            st.session_state.insight_paragraph = response.text.strip()

            st.markdown("### 📝 Business Insights")
            st.write(st.session_state.insight_paragraph)

            # === Report Generation Section ===
            st.subheader("📑 Detailed Report")
            if st.button("📥 Generate & Download Report"):
                st.session_state.generate_report = True

            if st.session_state.generate_report:
                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Arial", size=12)

                pdf.cell(200, 10, "Demand Forecasting Report", ln=True, align="C")
                pdf.ln(8)
                pdf.cell(200, 8, f"Last actual sales: {st.session_state.last_actual:.2f}", ln=True)
                pdf.cell(200, 8, f"Forecasted sales after {forecast_steps} days: {st.session_state.last_forecast_value:,.2f}", ln=True)
                pdf.cell(200, 8, f"Growth: {st.session_state.growth:.2f}%", ln=True)
                pdf.ln(6)

                pdf.set_font("Arial", 'B', 12)
                pdf.cell(200, 8, "Business Insights:", ln=True)
                pdf.set_font("Arial", size=12)
                safe_text = st.session_state.insight_paragraph.encode("latin-1", "replace").decode("latin-1")
                pdf.ln(4)
                pdf.multi_cell(0, 8, safe_text)

                pdf.ln(6)
                pdf.set_font("Arial", 'B', 12)
                pdf.cell(200, 8, "Forecasted Sales (sample rows):", ln=True)
                pdf.set_font("Arial", size=10)
                sample_table = st.session_state.forecast_df.tail(10).reset_index()
                for _, row in sample_table.iterrows():
                    date_str = pd.to_datetime(row["index"]).strftime("%Y-%m-%d")
                    forecast_str = f"{row['Forecasted Sales']:,.2f}"
                    pdf.multi_cell(0, 6, f"{date_str} | Forecast: {forecast_str}")

                # Save PDF to memory
                pdf_bytes = pdf.output(dest="S").encode("latin-1")
                st.download_button("⬇️ Download Report (PDF)", data=pdf_bytes, file_name="forecast_report.pdf", mime="application/pdf")

    except Exception as e:
        st.error(f"❌ Error: {e}")