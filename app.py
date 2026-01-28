import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

# -----------------------------
# Load Custom CSS
# -----------------------------
def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# -----------------------------
# Load Dataset Function
# -----------------------------
@st.cache_data
def load_data():
    """
    Load your custom dataset here.
    Replace 'customers.csv' with your filename.
    """
    df = pd.read_csv('./Dataset/Customer.csv')
    return df

df = load_data()
df.drop(columns=['Channel','Region'],inplace=True)

# -----------------------------
# App Title & Description
# -----------------------------
st.markdown("<h1 class='title'>🟢 Customer Segmentation Dashboard</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>This system uses K-Means Clustering to group customers based on their purchasing behavior and similarities.</p>",
    unsafe_allow_html=True
)

# -----------------------------
# Sidebar – Input Controls
# -----------------------------
st.sidebar.header("🔧 Clustering Controls")

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

feature_1 = st.sidebar.selectbox("Select Feature 1", numeric_columns)
feature_2 = st.sidebar.selectbox("Select Feature 2", numeric_columns)

k = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=10, value=3)

random_state = st.sidebar.number_input(
    "Random State (Optional)",
    min_value=0,
    max_value=1000,
    value=42
)

run_clustering = st.sidebar.button("🟦 Run Clustering")

# -----------------------------
# Validate Feature Selection
# -----------------------------
if feature_1 == feature_2:
    st.warning("⚠️ Please select two different numerical features.")
    st.stop()

# -----------------------------
# Run K-Means
# -----------------------------
if run_clustering:

    X = df[[feature_1, feature_2]]

    kmeans = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10
    )

    df["Cluster"] = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_

    # -----------------------------
    # Main Layout
    # -----------------------------
    col1, col2 = st.columns([2, 1])

    # -----------------------------
    # Visualization Section
    # -----------------------------
    with col1:
        st.subheader("📊 Cluster Visualization")

        fig, ax = plt.subplots(figsize=(8, 6))

        scatter = ax.scatter(
            df[feature_1],
            df[feature_2],
            c=df["Cluster"],
            cmap="viridis",
            alpha=0.7
        )

        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            c="red",
            s=200,
            marker="X",
            label="Cluster Centers"
        )

        ax.set_xlabel(feature_1)
        ax.set_ylabel(feature_2)
        ax.legend()

        st.pyplot(fig)

    # -----------------------------
    # Cluster Summary Section
    # -----------------------------
    with col2:
        st.subheader("📋 Cluster Summary")

        summary = (
            df.groupby("Cluster")
            .agg(
                Count=("Cluster", "count"),
                Feature_1_Avg=(feature_1, "mean"),
                Feature_2_Avg=(feature_2, "mean")
            )
            .reset_index()
        )

        st.dataframe(summary, use_container_width=True)

    # -----------------------------
    # Business Interpretation Section
    # -----------------------------
    st.subheader("💡 Business Interpretation")

    for _, row in summary.iterrows():
        st.markdown(
            f"""
            🟢 **Cluster {int(row['Cluster'])}**  
            Customers in this group show an average **{feature_1} = {row['Feature_1_Avg']:.2f}**  
            and **{feature_2} = {row['Feature_2_Avg']:.2f}**.  
            This group can be targeted with similar business strategies.
            """
        )

    # -----------------------------
    # Insight Box
    # -----------------------------
    st.markdown(
        """
        <div class="insight-box">
        📌 Customers in the same cluster exhibit similar purchasing behaviour and can be targeted with similar business strategies.
        </div>
        """,
        unsafe_allow_html=True
    )
