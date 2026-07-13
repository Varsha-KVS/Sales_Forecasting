import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence System",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Forecasting & Demand Intelligence System")

# Load dataset
df = pd.read_csv("train.csv")
forecast_df = pd.read_csv("xgb_results.csv")
anomaly_df = pd.read_csv("anomaly_results.csv")
segments_df = pd.read_csv("product_segments.csv", index_col=0)

original_df = df.copy()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)

if page == "Sales Overview":

    st.header("📈 Sales Overview")

    # Region Filter
    region = st.selectbox(
    "Select Region",
    ["All"] + sorted(original_df["Region"].unique().tolist())
    )

    if region == "All":
       df = original_df.copy()
    else:
       df = original_df[original_df["Region"] == region]

    # Category Filter
    category = st.selectbox(
      "Select Category",
      ["All"] + sorted(df["Category"].unique().tolist())
)

    if category != "All":
      df = df[df["Category"] == category]
    # Convert Order Date to datetime
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)

    # Extract Year
    df['Year'] = df['Order Date'].dt.year

    # Total Sales by Year
    yearly_sales = df.groupby('Year')['Sales'].sum()

    # Monthly Sales Trend
    df['YearMonth'] = df['Order Date'].dt.to_period('M').astype(str)

    monthly_sales = df.groupby('YearMonth')['Sales'].sum()

    st.subheader("Monthly Sales Trend")

    st.line_chart(monthly_sales)

    st.subheader("Total Sales by Year")

    st.bar_chart(yearly_sales)

elif page == "Forecast Explorer":

    st.header("📊 Forecast Explorer")

    horizon = st.selectbox(
        "Forecast Horizon",
        ["1 Month", "2 Months", "3 Months"]
    )

    st.write(f"Selected Forecast Horizon: {horizon}")

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(
        forecast_df["Date"],
        forecast_df["Actual"],
        marker="o",
        label="Actual Sales"
    )

    ax.plot(
        forecast_df["Date"],
        forecast_df["Predicted"],
        marker="s",
        linestyle="--",
        label="Predicted Sales"
    )

    ax.set_title("XGBoost Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.legend()

    st.pyplot(fig)

    st.subheader("Model Performance")

    st.write("MAE: 116.66")
    st.write("RMSE: 183.45")

elif page == "Anomaly Report":

    st.header("🚨 Anomaly Report")

    anomaly_df["Order Date"] = pd.to_datetime(anomaly_df["Order Date"])

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        anomaly_df["Order Date"],
        anomaly_df["Sales"],
        label="Sales"
    )

    anomalies = anomaly_df[anomaly_df["IF_Anomaly"] == 1]

    ax.scatter(
        anomalies["Order Date"],
        anomalies["Sales"],
        color="red",
        s=80,
        label="Anomaly"
    )

    ax.set_title("Detected Sales Anomalies")
    ax.set_xlabel("Order Date")
    ax.set_ylabel("Sales")
    ax.legend()

    st.pyplot(fig)

    st.subheader("Detected Anomalies")

    st.dataframe(
        anomalies[["Sub-Category", "Order Date", "Sales"]]
    )

elif page == "Product Demand Segments":

    st.header("📦 Product Demand Segments")

    st.subheader("PCA Cluster Visualization")

    fig, ax = plt.subplots(figsize=(10,6))

    scatter = ax.scatter(
        segments_df["PCA1"],
        segments_df["PCA2"],
        c=segments_df["Cluster"],
        cmap="viridis",
        s=120
    )

    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Product Demand Segments")

    plt.colorbar(scatter)

    st.pyplot(fig)

    st.subheader("Demand Groups")

    st.dataframe(
        segments_df[[
            "Demand_Group",
            "Total Sales",
            "Growth Rate",
            "Volatility",
            "Average Order Value"
        ]]
    )