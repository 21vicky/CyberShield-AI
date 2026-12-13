
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CyberShield AI | Security Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# ADVANCED DARK UI
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e2e8f0;
}

[data-testid="stHeader"] {
    background: rgba(11,17,32,0.95);
}

[data-testid="stSidebar"] {
    background: #101a2c;
    border-right: 1px solid #263750;
}

[data-testid="stSidebar"] p {
    color: #cbd5e1;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #172338, #111c30);
    border: 1px solid #293b56;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
}

[data-testid="stMetricDelta"] {
    color: #4ade80 !important;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

.stButton button, .stDownloadButton button {
    border-radius: 9px;
    font-weight: 600;
}

div[data-testid="stFileUploader"] {
    background: #142137;
    border: 1px dashed #3b82f6;
    border-radius: 12px;
    padding: 15px;
}

hr {
    border-color: #293b56;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293b56;
    border-radius: 10px;
}

.section-caption {
    color: #94a3b8;
    font-size: 13px;
}

.status-online {
    color: #4ade80;
    font-weight: 600;
}

.footer {
    color: #64748b;
    text-align: center;
    padding: 20px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# MODEL LOADING
# ==========================================================

@st.cache_resource
def load_model():
    return joblib.load("models/cybershield_model.joblib")


@st.cache_data
def load_dataset():
    data = pd.read_csv(
        "data/processed_traffic.csv",
        low_memory=False
    )
    data.columns = data.columns.str.strip()
    data["Label"] = data["Label"].astype(str).str.strip()
    return data


try:
    bundle = load_model()

    model = bundle["model"]
    feature_names = bundle["feature_names"]

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown("# 🛡️ CyberShield AI")

    st.caption("INTELLIGENT NETWORK SECURITY")

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Select Module",
        [
            "Dashboard",
            "Threat Detection",
            "Model Insights",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### System Status")

    st.markdown(
        '<p class="status-online">● MODEL ONLINE</p>',
        unsafe_allow_html=True
    )

    st.caption("Algorithm: Random Forest")
    st.caption(f"Features: {len(feature_names)}")
    st.caption("Classes: BENIGN / DDoS")

    st.markdown("---")

    st.caption("CyberShield AI v2.0")
    st.caption("Day 23 / 30 AI Challenge")


# ==========================================================
# DASHBOARD
# ==========================================================

if page == "Dashboard":

    st.title("🛡️ CyberShield AI")

    st.caption(
        "AI-POWERED NETWORK INTRUSION DETECTION SYSTEM"
    )

    st.success("Machine Learning Model Loaded Successfully")

    try:
        df = load_dataset()

    except Exception as e:
        st.error(f"Dataset loading failed: {e}")
        st.stop()

    # Dataset statistics
    total_records = len(df)

    benign = (df["Label"] == "BENIGN").sum()

    attacks = (df["Label"] == "DDoS").sum()

    attack_rate = (
        attacks / total_records * 100
        if total_records else 0
    )

    st.markdown("## Security Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Traffic",
        f"{total_records:,}"
    )

    c2.metric(
        "Normal Traffic",
        f"{benign:,}"
    )

    c3.metric(
        "DDoS Records",
        f"{attacks:,}"
    )

    c4.metric(
        "DDoS Share",
        f"{attack_rate:.2f}%"
    )

    st.markdown("---")

    # Traffic analytics
    left, right = st.columns([1.5, 1])

    with left:

        st.markdown("### Network Traffic Distribution")

        distribution = (
            df["Label"]
            .value_counts()
            .reindex(["BENIGN", "DDoS"], fill_value=0)
        )

        st.bar_chart(
            distribution,
            color="#38bdf8"
        )

    with right:

        st.markdown("### Traffic Composition")

        st.write(
            f"🟢 BENIGN: {benign:,} records"
        )

        st.progress(
            benign / total_records if total_records else 0
        )

        st.write(
            f"🔴 DDoS: {attacks:,} records"
        )

        st.progress(
            attacks / total_records if total_records else 0
        )

        st.info(
            "These figures describe the cleaned training dataset, "
            "not live network traffic."
        )

    st.markdown("---")

    # Model information
    st.markdown("### Model Information")

    m1, m2, m3 = st.columns(3)

    m1.metric("Algorithm", "Random Forest")

    m2.metric("Input Features", len(feature_names))

    m3.metric("Detection Classes", "2")

    st.markdown("---")

    st.markdown("### Security Capabilities")

    a, b, c = st.columns(3)

    with a:
        st.markdown("#### 🟢 Normal Traffic")
        st.caption("Identifies BENIGN network flows.")

    with b:
        st.markdown("#### 🔴 DDoS Detection")
        st.caption("Classifies potential DDoS traffic.")

    with c:
        st.markdown("#### 📊 Traffic Analytics")
        st.caption("Analyzes uploaded network traffic.")

    st.caption(
        "CyberShield AI currently performs offline CSV-based "
        "intrusion detection."
    )


# ==========================================================
# THREAT DETECTION
# ==========================================================

elif page == "Threat Detection":

    st.title("🔍 Network Threat Detection")

    st.caption(
        "UPLOAD · ANALYZE · CLASSIFY · VALIDATE"
    )

    st.markdown(
        "Upload a CIC-IDS2017-compatible CSV file "
        "to analyze network traffic."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"],
        help="CSV must contain all 78 trained model features."
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(
                uploaded_file,
                low_memory=False
            )

            input_df.columns = input_df.columns.str.strip()

            st.markdown("### File Information")

            st.caption(
                f"File: {uploaded_file.name} | "
                f"Rows: {len(input_df):,} | "
                f"Columns: {len(input_df.columns)}"
            )

            missing_columns = [
                col for col in feature_names
                if col not in input_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing {len(missing_columns)} required features."
                )

                st.write(missing_columns)

                st.stop()

            # Prepare input
            X = input_df[feature_names].copy()

            for col in feature_names:

                X[col] = pd.to_numeric(
                    X[col],
                    errors="coerce"
                )

            X = X.replace(
                [np.inf, -np.inf],
                np.nan
            )

            valid_mask = X.notna().all(axis=1)

            X_valid = X.loc[valid_mask]

            invalid_count = int((~valid_mask).sum())

            if X_valid.empty:

                st.error(
                    "No valid numerical network traffic records found."
                )

                st.stop()

            # Resource protection
            MAX_RECORDS = 50000

            total_valid = len(X_valid)

            if total_valid > MAX_RECORDS:

                st.warning(
                    "Large upload detected. "
                    "Analyzing the first 50,000 valid records."
                )

                X_valid = X_valid.iloc[:MAX_RECORDS]

            # Model predictions
            with st.spinner(
                "Analyzing network traffic using Random Forest..."
            ):

                predictions = model.predict(X_valid)

                probabilities = model.predict_proba(X_valid)

            prediction_series = pd.Series(
                predictions,
                index=X_valid.index
            )

            # Create results
            results = input_df.loc[
                X_valid.index
            ].copy()

            results["Prediction"] = prediction_series.map({
                0: "BENIGN",
                1: "DDoS"
            })

            results["Confidence"] = (
                probabilities.max(axis=1) * 100
            ).round(2)

            benign_count = int(
                (results["Prediction"] == "BENIGN").sum()
            )

            attack_count = int(
                (results["Prediction"] == "DDoS").sum()
            )

            # Results summary
            st.success(
                f"Analysis completed: {len(results):,} valid records"
            )

            st.markdown("---")

            st.markdown("### Detection Summary")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Analyzed Records",
                f"{len(results):,}"
            )

            c2.metric(
                "Normal Traffic",
                f"{benign_count:,}"
            )

            c3.metric(
                "DDoS Detected",
                f"{attack_count:,}"
            )

            c4.metric(
                "Invalid Rows",
                f"{invalid_count:,}"
            )

            st.markdown("---")

            # Prediction charts
            left, right = st.columns(2)

            with left:

                st.markdown("### Prediction Distribution")

                prediction_counts = (
                    results["Prediction"]
                    .value_counts()
                    .reindex(
                        ["BENIGN", "DDoS"],
                        fill_value=0
                    )
                )

                st.bar_chart(
                    prediction_counts,
                    color="#38bdf8"
                )

            with right:

                st.markdown("### Prediction Percentages")

                st.write(
                    f"BENIGN: "
                    f"{benign_count / len(results) * 100:.2f}%"
                )

                st.progress(
                    benign_count / len(results)
                )

                st.write(
                    f"DDoS: "
                    f"{attack_count / len(results) * 100:.2f}%"
                )

                st.progress(
                    attack_count / len(results)
                )

            st.markdown("---")

            # ==================================================
            # ACTUAL VS PREDICTED VALIDATION
            # ==================================================

            st.markdown("## 🧪 Actual vs Predicted Validation")

            if "Label" in results.columns:

                actual = (
                    results["Label"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .map({
                        "BENIGN": 0,
                        "DDOS": 1
                    })
                )

                predicted = results["Prediction"].map({
                    "BENIGN": 0,
                    "DDoS": 1
                })

                label_mask = actual.notna()

                if label_mask.any():

                    y_true = actual[label_mask].astype(int)

                    y_pred = predicted[label_mask].astype(int)

                    accuracy = accuracy_score(
                        y_true,
                        y_pred
                    )

                    precision = precision_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    )

                    recall = recall_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    )

                    f1 = f1_score(
                        y_true,
                        y_pred,
                        zero_division=0
                    )

                    st.success(
                        "Original labels found. Model predictions "
                        "can be compared against actual labels."
                    )

                    v1, v2, v3, v4 = st.columns(4)

                    v1.metric(
                        "Accuracy",
                        f"{accuracy * 100:.2f}%"
                    )

                    v2.metric(
                        "DDoS Precision",
                        f"{precision * 100:.2f}%"
                    )

                    v3.metric(
                        "DDoS Recall",
                        f"{recall * 100:.2f}%"
                    )

                    v4.metric(
                        "DDoS F1-Score",
                        f"{f1 * 100:.2f}%"
                    )

                    # Confusion matrix
                    st.markdown("### Confusion Matrix")

                    cm = confusion_matrix(
                        y_true,
                        y_pred,
                        labels=[0, 1]
                    )

                    cm_df = pd.DataFrame(
                        cm,
                        index=[
                            "Actual BENIGN",
                            "Actual DDoS"
                        ],
                        columns=[
                            "Predicted BENIGN",
                            "Predicted DDoS"
                        ]
                    )

                    st.dataframe(
                        cm_df,
                        use_container_width=True
                    )

                    tn, fp, fn, tp = cm.ravel()

                    x1, x2, x3, x4 = st.columns(4)

                    x1.metric("True Negatives", f"{tn:,}")

                    x2.metric("False Positives", f"{fp:,}")

                    x3.metric("False Negatives", f"{fn:,}")

                    x4.metric("True Positives", f"{tp:,}")

                    # Classification report
                    st.markdown("### Classification Report")

                    report = classification_report(
                        y_true,
                        y_pred,
                        labels=[0, 1],
                        target_names=["BENIGN", "DDoS"],
                        output_dict=True,
                        zero_division=0
                    )

                    report_df = pd.DataFrame(
                        report
                    ).transpose()

                    st.dataframe(
                        report_df.round(4),
                        use_container_width=True
                    )

                    st.caption(
                        f"Validation used {len(y_true):,} records "
                        "with recognized actual labels."
                    )

                    if (~label_mask).any():

                        st.warning(
                            f"{int((~label_mask).sum()):,} records "
                            "had unrecognized actual labels and were "
                            "excluded from validation."
                        )

                    st.info(
                        "This upload is from the dataset used during "
                        "training. These validation metrics are not "
                        "independent generalization results."
                    )

                else:

                    st.warning(
                        "No recognized BENIGN or DDoS actual labels found."
                    )

            else:

                st.info(
                    "No original Label column found. "
                    "Predictions are available, but actual-vs-predicted "
                    "validation cannot be performed."
                )

            st.markdown("---")

            # Prediction details
            st.markdown("### Prediction Details")

            display_columns = [
                "Prediction",
                "Confidence"
            ]

            st.dataframe(
                results[display_columns].head(100),
                use_container_width=True
            )

            # Download report
            csv_data = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Detection Report",
                data=csv_data,
                file_name="cybershield_detection_report.csv",
                mime="text/csv",
                use_container_width=True
            )

            if attack_count > 0:

                st.warning(
                    f"⚠️ Potential DDoS traffic classified in "
                    f"{attack_count:,} records."
                )

            else:

                st.success(
                    "No DDoS traffic was classified in the analyzed records."
                )

            if invalid_count > 0:

                st.info(
                    f"{invalid_count:,} invalid rows were skipped "
                    "from the uploaded file."
                )

            if total_valid > MAX_RECORDS:

                st.info(
                    f"{total_valid - MAX_RECORDS:,} additional valid "
                    "records were not analyzed because of the "
                    "50,000-record processing limit."
                )

        except Exception as e:

            st.error(
                f"Threat detection failed: {e}"
            )


# ==========================================================
# MODEL INSIGHTS
# ==========================================================

elif page == "Model Insights":

    st.title("🧠 Model Intelligence")

    st.caption(
        "RANDOM FOREST · FEATURE IMPORTANCE · MODEL ANALYTICS"
    )

    st.success("Trained Random Forest model loaded")

    st.markdown("### Model Configuration")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Algorithm",
        "Random Forest"
    )

    c2.metric(
        "Trees",
        model.n_estimators
    )

    c3.metric(
        "Features",
        len(feature_names)
    )

    st.markdown("---")

    st.markdown("### Top 15 Important Features")

    if hasattr(model, "feature_importances_"):

        importance = pd.Series(
            model.feature_importances_,
            index=feature_names
        ).sort_values(ascending=False)

        top_features = importance.head(15).sort_values()

        st.bar_chart(
            top_features,
            horizontal=True,
            color="#38bdf8"
        )

        st.markdown("### Feature Importance Table")

        importance_df = pd.DataFrame({
            "Feature": importance.index,
            "Importance": importance.values
        })

        importance_df["Importance (%)"] = (
            importance_df["Importance"] * 100
        ).round(4)

        st.dataframe(
            importance_df.head(15),
            use_container_width=True
        )

    else:

        st.warning(
            "Feature importance is not available for this model."
        )

    st.markdown("---")

    st.info(
        "Feature importance indicates how much a feature contributes "
        "to the Random Forest's split-based decisions. It does not "
        "prove causation or explain individual predictions."
    )


# ==========================================================
# ABOUT
# ==========================================================

elif page == "About":

    st.title("About CyberShield AI")

    st.caption(
        "AI-POWERED NETWORK INTRUSION DETECTION"
    )

    st.markdown("""
    ## 🛡️ Project Overview

    CyberShield AI is a machine-learning-based network
    intrusion detection application.

    It analyzes network flow records and classifies them
    into two categories:

    - **BENIGN:** Normal network traffic.
    - **DDoS:** Potential Distributed Denial of Service traffic.

    ### Technologies

    | Technology | Purpose |
    |---|---|
    | Python | Core development |
    | Pandas | Data processing |
    | NumPy | Numerical operations |
    | Scikit-learn | Machine learning |
    | Random Forest | Traffic classification |
    | Streamlit | Interactive dashboard |
    | Joblib | Model persistence |

    ### Dataset

    CIC-IDS2017

    ### Model

    Random Forest Classifier

    ### Current Capabilities

    - CSV-based traffic analysis
    - Binary intrusion classification
    - Prediction confidence
    - Actual vs predicted validation
    - Confusion matrix
    - Feature importance
    - Downloadable reports

    ### Limitations

    - Not connected to live network traffic.
    - Detects only BENIGN and DDoS classes.
    - Predictions depend on compatible input features.
    - Not a replacement for production security monitoring.
    """)

    st.markdown("---")

    st.markdown("### Developer Project")

    st.write("CyberShield AI | 30 Days AI Project Challenge")

    st.write("GitHub: [21vicky/CyberShield-AI](https://github.com/21vicky/CyberShield-AI)")


# ==========================================================
# FOOTER
# ==========================================================

st.markdown(
    """
    <div class="footer">
        🛡️ CyberShield AI v2.0 |
        Intelligent Network Intrusion Detection |
        Built with Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
