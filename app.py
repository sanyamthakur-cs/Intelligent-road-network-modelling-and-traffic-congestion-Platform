
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Traffic Congestion Dashboard", layout="wide")
st.title("Traffic Congestion Dashboard")
st.caption("Road network: OpenStreetMap (real). Traffic demand: simulated.")


@st.cache_data
def load_csv(path, usecols=None):
    return pd.read_csv(path, usecols=usecols)


def safe_csv(path, **kwargs):
    try:
        return load_csv(path, **kwargs)
    except FileNotFoundError:
        return None


df = safe_csv("traffic_congestion_data.csv",
              usecols=["u", "v", "highway", "congestion_ratio", "effective_speed_kph"])
if df is None:
    st.error("traffic_congestion_data.csv not found. Run the prediction cell in Colab first.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Avg Congestion", f"{df['congestion_ratio'].mean():.2f}")
col2.metric("Avg Effective Speed (km/h)", f"{df['effective_speed_kph'].mean():.1f}")
col3.metric("Segments", f"{df[['u', 'v']].drop_duplicates().shape[0]:,}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Peak vs Off-Peak", "Weekly Trend", "Road Type & Vehicle Mix",
     "ML Forecast", "AI Insights"]
)

with tab1:
    st.subheader("Overview")
    row1_col1, row1_col2 = st.columns(2)
    row2_col1, row2_col2 = st.columns(2)

    with row1_col1:
        st.markdown("**Congestion Ratio Distribution**")
        fig1 = px.histogram(df, x="congestion_ratio", nbins=30, color_discrete_sequence=["tomato"])
        fig1.update_layout(height=320, margin=dict(t=20))
        st.plotly_chart(fig1)

    with row1_col2:
        st.markdown("**Peak vs Off-Peak Congestion**")
        peak_df = safe_csv("peak_vs_offpeak.csv")
        if peak_df is not None:
            peak_df = peak_df.copy()
            peak_df["label"] = peak_df["is_peak_hour"].map({0: "Off-Peak", 1: "Peak"})
            fig2 = px.bar(peak_df, x="label", y="congestion_ratio", color="label",
                          color_discrete_map={"Off-Peak": "seagreen", "Peak": "tomato"})
            fig2.update_layout(showlegend=False, height=320, margin=dict(t=20))
            st.plotly_chart(fig2)
        else:
            st.info("peak_vs_offpeak.csv not found.")

    with row2_col1:
        st.markdown("**Week-over-Week Trend**")
        weekly_df = safe_csv("weekly_trend.csv")
        if weekly_df is not None:
            fig3 = px.line(weekly_df, x="week", y="congestion_ratio", markers=True)
            fig3.update_layout(height=320, margin=dict(t=20))
            st.plotly_chart(fig3)
        else:
            st.info("weekly_trend.csv not found.")

    with row2_col2:
        st.markdown("**Congestion by Road Type**")
        highway_df = safe_csv("highway_breakdown.csv")
        if highway_df is not None:
            fig4 = px.bar(highway_df.sort_values("congestion_ratio", ascending=False),
                          x="highway", y="congestion_ratio", color="congestion_ratio",
                          color_continuous_scale="Reds")
            fig4.update_layout(height=320, margin=dict(t=20))
            st.plotly_chart(fig4)
        else:
            st.info("highway_breakdown.csv not found.")

    st.markdown("---")
    st.markdown("**Most Congested Segments**")
    top = (df.groupby(["u", "v", "highway"])["congestion_ratio"].mean()
             .sort_values(ascending=False).head(15))
    st.dataframe(top.reset_index())

with tab2:
    peak_df = safe_csv("peak_vs_offpeak.csv")
    if peak_df is not None:
        peak_df = peak_df.copy()
        peak_df["is_peak_hour"] = peak_df["is_peak_hour"].map({0: "Off-Peak", 1: "Peak"})
        c1, c2 = st.columns(2)
        c1.bar_chart(peak_df.set_index("is_peak_hour")["congestion_ratio"])
        c2.bar_chart(peak_df.set_index("is_peak_hour")["effective_speed_kph"])
        st.dataframe(peak_df)
    else:
        st.info("Run the prediction cell to generate peak vs off-peak data.")

with tab3:
    weekly_df = safe_csv("weekly_trend.csv")
    weekday_df = safe_csv("weekday_breakdown.csv")
    if weekly_df is not None and weekday_df is not None:
        st.line_chart(weekly_df.set_index("week")["congestion_ratio"])
        weekday_df = weekday_df.copy()
        weekday_df["day_of_week"] = weekday_df["day_of_week"].map(
            {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"})
        st.bar_chart(weekday_df.set_index("day_of_week")["congestion_ratio"])
    else:
        st.info("Run the prediction cell to generate weekly trend data.")

with tab4:
    hwy_df = safe_csv("highway_breakdown.csv")
    vehicle_df = safe_csv("vehicle_mix.csv")
    if hwy_df is not None and vehicle_df is not None:
        st.dataframe(hwy_df.sort_values("congestion_ratio", ascending=False))
        st.bar_chart(vehicle_df.set_index("vehicle_class")["avg_share"])
    else:
        st.info("Run the prediction cell to generate road type / vehicle mix data.")

with tab5:
    st.subheader("Feature Importances")
    importances_df = safe_csv("feature_importances.csv")
    if importances_df is not None:
        st.dataframe(importances_df)
    else:
        st.info("feature_importances.csv not found.")
    st.subheader("Forecast: Most Congested Segments Next Period")
    forecast_df = safe_csv("forecast_summary.csv")
    if forecast_df is not None:
        st.dataframe(forecast_df)
    else:
        st.info("forecast_summary.csv not found.")

with tab6:
    st.subheader("AI Insights")
    try:
        with open("ai_analysis.txt") as f:
            st.write(f.read())
    except FileNotFoundError:
        st.info("Run the Groq cell to generate the AI analysis.")
