# streamlit_app/app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from utils import load_features, load_metrics_table, load_model, predict_last, TARGET

st.set_page_config(page_title="💧 Smart Home Water Forecasting", layout="wide")

st.title("💧 Smart Home Water Forecasting Dashboard")
st.caption("Prophet, ARIMA, and XGBoost (optimized) — daily usage forecasting")

tab1, tab2, tab3 = st.tabs(["Overview", "Model Comparison", "Forecast Explorer"])

with tab1:
    st.subheader("Dataset preview")
    df = load_features()
    st.write(df[["date", TARGET]].tail(10))

    st.subheader("Daily usage (last 180 days)")
    plot_df = df.tail(180)
    fig = px.line(plot_df, x="date", y=TARGET, title="Daily water usage")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Model metrics")
    comp = load_metrics_table()
    if comp.empty:
        st.info("No metrics yet. Run training scripts first.")
    else:
        st.dataframe(comp)

    if not comp.empty:
        fig2 = px.bar(comp, x="Model", y="RMSE", text="RMSE", title="RMSE by model")
        st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader("Optimized XGBoost forecast (holdout)")
    model = load_model("models/xgboost_optimized.json")
    if model is None:
        st.warning("Train the optimized XGBoost first.")
    else:
        pred_df = predict_last(model, df)
        fig3 = px.line(pred_df, x="date", y=[TARGET, "prediction"], title="Actual vs Forecast")
        st.plotly_chart(fig3, use_container_width=True)

        st.download_button(
            "Download predictions CSV",
            pred_df.to_csv(index=False).encode("utf-8"),
            file_name="xgb_predictions.csv",
            mime="text/csv"
        )

st.markdown("---")
st.caption("Tip: re-run `src/compare_models.py` after training to refresh the comparison table.")
