import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import io
import matplotlib.pyplot as plt
from datetime import datetime

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

st.set_page_config(
    page_title="SaferCyber - AI Threat Detection",
    page_icon="🛡️",
    layout="wide",
)

# ============================================================
# CUSTOM STYLING
# ============================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%);
}
h1, h2, h3 { color: #e2e8f0 !important; }
p, span, label, .stMarkdown { color: #cbd5e1; }

div[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px 18px;
}
div[data-testid="stMetricValue"] { color: #22d3ee; }

section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}

.hero {
    background: linear-gradient(120deg, #0ea5e9 0%, #6366f1 100%);
    padding: 28px 32px;
    border-radius: 16px;
    margin-bottom: 24px;
}
.hero h1 { color: white !important; margin: 0; }
.hero p { color: #e0f2fe; margin-top: 6px; }

.card {
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 12px;
}

div.stButton > button {
    background: linear-gradient(120deg, #0ea5e9, #6366f1);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 20px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🛡️ SaferCyber — AI-Based Cyber Threat Detection Framework</h1>
<p>Random Forest · SVM · XGBoost — trained on CICIDS2017 — with explainability, live simulation, and reporting</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# LOAD ARTIFACTS
# ============================================================
@st.cache_resource
def load_artifacts():
    model_files = {
        "Random Forest": "models/model_rf.pkl",
        "SVM": "models/model_svm.pkl",
        "XGBoost": "models/model_xgb.pkl",
    }
    models = {}
    for name, path in model_files.items():
        try:
            models[name] = joblib.load(path)
        except FileNotFoundError:
            continue

    encoder = joblib.load("models/label_encoder.pkl")
    scaler = joblib.load("models/scaler.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")

    try:
        metrics = joblib.load("models/model_metrics.pkl")
    except FileNotFoundError:
        metrics = {}

    return models, encoder, scaler, feature_columns, metrics


try:
    models, encoder, scaler, feature_columns, metrics = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Could not load required files from `models/`.\n\nDetails: {e}\n\n"
        "Run `streamlit run app.py` from inside the project folder, and make sure "
        "`label_encoder.pkl`, `scaler.pkl`, and `feature_columns.pkl` exist in `models/`."
    )
    st.stop()

if not models:
    st.error(
        "No trained model files found in `models/` "
        "(expected `model_rf.pkl`, `model_svm.pkl`, and/or `model_xgb.pkl`). "
        "Run the training notebook first."
    )
    st.stop()

# ============================================================
# SESSION STATE
# ============================================================
for key, default in [
    ("raw_df", None),
    ("features_df", None),
    ("results_df", None),
    ("original_labels", None),
    ("model_name", list(models.keys())[0]),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ============================================================
# HELPERS
# ============================================================
def validate_and_prepare(df):
    original_labels = None
    if "Attack Type" in df.columns:
        original_labels = df["Attack Type"]
        df_features = df.drop("Attack Type", axis=1)
    else:
        df_features = df.copy()

    missing = set(feature_columns) - set(df_features.columns)
    if missing:
        return None, None, missing

    df_features = df_features[feature_columns]
    return df_features, original_labels, None


def run_prediction(model_name, df_features):
    scaled = scaler.transform(df_features)
    model = models[model_name]
    preds = model.predict(scaled)
    labels = encoder.inverse_transform(preds)
    return labels, scaled


def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return buf


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.markdown("## 🧭 Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "🔍 Threat Detection",
        "📊 Model Comparison",
        "🧠 Explainability",
        "⏱️ Real-Time Simulation",
        "📄 Reports",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption(f"Loaded models: {', '.join(models.keys())}")

# ============================================================
# PAGE: HOME
# ============================================================
if page == "🏠 Home":

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="card"><h3>📦 Dataset</h3><p>CICIDS2017 (Cleaned)</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="card"><h3>🤖 Models</h3><p>{", ".join(models.keys())}</p></div>', unsafe_allow_html=True)
    with col3:
        best_model = max(metrics, key=lambda k: metrics[k]["Accuracy"]) if metrics else "N/A"
        st.markdown(f'<div class="card"><h3>🏆 Best Model</h3><p>{best_model}</p></div>', unsafe_allow_html=True)

    st.subheader("How to use this app")
    st.markdown("""
    1. **Threat Detection** — upload a CSV of network traffic and pick a model to run predictions.
    2. **Model Comparison** — see accuracy, precision, recall, and F1 across all trained models.
    3. **Explainability** — see *why* the model flagged a specific row as an attack.
    4. **Real-Time Simulation** — replay your dataset row-by-row like a live traffic feed.
    5. **Reports** — download a PDF summary of your results.
    """)

    if metrics:
        st.subheader("Model Accuracy at a Glance")
        acc_df = pd.DataFrame({name: vals["Accuracy"] for name, vals in metrics.items()}, index=["Accuracy"]).T
        st.bar_chart(acc_df)

# ============================================================
# PAGE: THREAT DETECTION
# ============================================================
elif page == "🔍 Threat Detection":

    st.header("Upload Network Traffic Dataset")

    colA, colB = st.columns([2, 1])
    with colA:
        uploaded_file = st.file_uploader("Choose CSV File", type="csv")
    with colB:
        model_name = st.selectbox("Model", list(models.keys()), key="model_select")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read the uploaded CSV: {e}")
            st.stop()

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        df_features, original_labels, missing = validate_and_prepare(df)

        if missing:
            st.error(f"Uploaded file is missing columns the model needs:\n\n{sorted(missing)}")
            st.stop()

        if st.button("Run Threat Detection"):
            labels, scaled = run_prediction(model_name, df_features)

            results_df = df.copy()
            results_df["Predicted Attack"] = labels

            st.session_state.raw_df = df
            st.session_state.features_df = df_features
            st.session_state.results_df = results_df
            st.session_state.original_labels = original_labels
            st.session_state.model_name = model_name

    if st.session_state.results_df is not None:
        results_df = st.session_state.results_df

        total_records = len(results_df)
        pred_col = results_df["Predicted Attack"].astype(str).str.upper()
        benign_count = int((pred_col == "BENIGN").sum())
        threat_count = total_records - benign_count

        st.subheader("Summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", f"{total_records:,}")
        c2.metric("Benign", f"{benign_count:,}")
        c3.metric("Threats Detected", f"{threat_count:,}")

        st.subheader("Prediction Results")
        st.dataframe(results_df.head(20))

        attack_count = results_df["Predicted Attack"].value_counts()

        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.subheader("Bar Chart")
            st.bar_chart(attack_count)
        with chart_col2:
            st.subheader("Pie Chart")
            fig, ax = plt.subplots(figsize=(6, 6))
            attack_count.plot.pie(autopct="%1.1f%%", ax=ax)
            ax.set_ylabel("")
            st.pyplot(fig)

        if st.session_state.original_labels is not None:
            from sklearn.metrics import accuracy_score
            acc = accuracy_score(st.session_state.original_labels, results_df["Predicted Attack"])
            st.success(f"Accuracy on this file (ground truth available): {acc*100:.2f}%")

        csv = results_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Prediction Report (CSV)", csv, "prediction_report.csv", "text/csv")
    else:
        st.info("Upload a CSV and click 'Run Threat Detection' to see results.")

# ============================================================
# PAGE: MODEL COMPARISON
# ============================================================
elif page == "📊 Model Comparison":

    st.header("Model Comparison")

    if not metrics:
        st.warning(
            "No `models/model_metrics.pkl` found. Run the notebook cell that trains "
            "SVM/XGBoost and saves `model_metrics` to see this comparison."
        )
    else:
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df.style.format("{:.4f}").highlight_max(axis=0, color="#0ea5e9"))

        st.subheader("Accuracy Comparison")
        st.bar_chart(metrics_df["Accuracy"])

        st.subheader("All Metrics")
        fig, ax = plt.subplots(figsize=(9, 5))
        metrics_df.plot(kind="bar", ax=ax)
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        plt.xticks(rotation=0)
        st.pyplot(fig)

        best_model = metrics_df["Accuracy"].idxmax()
        st.success(f"🏆 Best performing model: **{best_model}** ({metrics_df.loc[best_model, 'Accuracy']*100:.2f}% accuracy)")

# ============================================================
# PAGE: EXPLAINABILITY
# ============================================================
elif page == "🧠 Explainability":

    st.header("Model Explainability")

    if st.session_state.features_df is None:
        st.info("Run a detection on the **Threat Detection** page first, then come back here.")
    else:
        model_name = st.session_state.model_name
        model = models[model_name]
        df_features = st.session_state.features_df
        results_df = st.session_state.results_df

        st.markdown(f"Explaining predictions from **{model_name}**")

        row_idx = st.number_input(
            "Row index to explain",
            min_value=0, max_value=len(df_features) - 1, value=0, step=1
        )

        st.write("Selected record's predicted class:", results_df.iloc[row_idx]["Predicted Attack"])

        if model_name in ("Random Forest", "XGBoost"):
            if not SHAP_AVAILABLE:
                st.warning("Install `shap` (`pip install shap`) to see per-prediction explanations.")
            else:
                with st.spinner("Computing SHAP values..."):
                    scaled_row = scaler.transform(df_features.iloc[[row_idx]])
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(scaled_row)
                    pred_class_idx = model.predict(scaled_row)[0]

                    # Handle every shape shap might return, across versions:
                    # - list of arrays, one per class, each (n_samples, n_features)
                    # - ndarray (n_samples, n_features)                [binary/regression]
                    # - ndarray (n_samples, n_features, n_classes)     [newer multiclass API]
                    # - ndarray (n_features,)                          [already flat]
                    if isinstance(shap_values, list):
                        values = np.array(shap_values[pred_class_idx][0]).flatten()
                    else:
                        arr = np.array(shap_values)
                        if arr.ndim == 3:
                            values = arr[0, :, pred_class_idx].flatten()
                        elif arr.ndim == 2:
                            values = arr[0].flatten()
                        else:
                            values = arr.flatten()

                    # Safety net: lengths must match feature_columns exactly
                    if len(values) != len(feature_columns):
                        st.error(
                            f"SHAP output length ({len(values)}) doesn't match "
                            f"feature count ({len(feature_columns)}). Your installed "
                            "shap version may need updating: pip install -U shap"
                        )
                        st.stop()

                    contrib_df = pd.DataFrame({
                        "Feature": feature_columns,
                        "SHAP Value": values
                    }).sort_values("SHAP Value", key=abs, ascending=False).head(15)

                    fig, ax = plt.subplots(figsize=(8, 6))
                    colors = ["#ef4444" if v > 0 else "#22c55e" for v in contrib_df["SHAP Value"]]
                    ax.barh(contrib_df["Feature"], contrib_df["SHAP Value"], color=colors)
                    ax.invert_yaxis()
                    ax.set_xlabel("SHAP value (impact on prediction)")
                    ax.set_title("Top 15 Features Driving This Prediction")
                    st.pyplot(fig)
                    st.caption("Red = pushes toward the predicted class · Green = pushes away")

            # Global feature importance (always available for tree models)
            st.subheader("Global Feature Importance")
            importance_df = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=False).head(10)

            fig2, ax2 = plt.subplots(figsize=(8, 5))
            ax2.barh(importance_df["Feature"], importance_df["Importance"], color="#6366f1")
            ax2.invert_yaxis()
            ax2.set_title("Top 10 Important Features (Overall Model)")
            st.pyplot(fig2)

        else:
            st.info(
                "Per-prediction SHAP explanations are only shown for tree-based models "
                "(Random Forest, XGBoost) here, since SVM explanations are much slower to compute. "
                "Switch models on the Threat Detection page to explore explainability."
            )

# ============================================================
# PAGE: REAL-TIME SIMULATION
# ============================================================
elif page == "⏱️ Real-Time Simulation":

    st.header("Real-Time Traffic Simulation")

    if st.session_state.features_df is None:
        st.info("Run a detection on the **Threat Detection** page first, then come back here.")
    else:
        df_features = st.session_state.features_df
        raw_df = st.session_state.raw_df
        model_name = st.session_state.model_name

        max_rows = st.slider("Number of rows to simulate", 5, min(200, len(df_features)), min(50, len(df_features)))
        speed = st.slider("Delay per row (seconds)", 0.05, 1.0, 0.2)

        start = st.button("▶ Start Simulation")

        if start:
            scaled_all = scaler.transform(df_features.iloc[:max_rows])
            model = models[model_name]
            preds = model.predict(scaled_all)
            labels = encoder.inverse_transform(preds)

            progress = st.progress(0)
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            live_table = st.empty()
            live_chart = st.empty()

            seen_labels = []
            for i in range(max_rows):
                seen_labels.append(labels[i])
                counts = pd.Series(seen_labels).value_counts()

                benign = int(sum(1 for l in seen_labels if str(l).upper() == "BENIGN"))
                threats = len(seen_labels) - benign

                metric_col1.metric("Rows Processed", f"{i+1}/{max_rows}")
                metric_col2.metric("Benign", benign)
                metric_col3.metric("Threats", threats)

                live_table.dataframe(
                    pd.DataFrame({"Row": range(1, i + 2), "Predicted Attack": seen_labels}).tail(10),
                    use_container_width=True,
                )
                live_chart.bar_chart(counts)

                progress.progress((i + 1) / max_rows)
                time.sleep(speed)

            st.success("Simulation complete.")

# ============================================================
# PAGE: REPORTS
# ============================================================
elif page == "📄 Reports":

    st.header("Downloadable Report")

    if st.session_state.results_df is None:
        st.info("Run a detection on the **Threat Detection** page first, then come back here.")
    else:
        results_df = st.session_state.results_df
        model_name = st.session_state.model_name
        attack_count = results_df["Predicted Attack"].value_counts()

        total_records = len(results_df)
        pred_col = results_df["Predicted Attack"].astype(str).str.upper()
        benign_count = int((pred_col == "BENIGN").sum())
        threat_count = total_records - benign_count

        st.write(f"Model used: **{model_name}**")
        st.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        st.dataframe(attack_count)

        if not FPDF_AVAILABLE:
            st.warning("Install `fpdf2` (`pip install fpdf2`) to enable PDF report generation.")
        else:
            if st.button("Generate PDF Report"):
                fig, ax = plt.subplots(figsize=(6, 6))
                attack_count.plot.pie(autopct="%1.1f%%", ax=ax)
                ax.set_ylabel("")
                pie_bytes = fig_to_bytes(fig)
                plt.close(fig)

                fig2, ax2 = plt.subplots(figsize=(7, 4))
                attack_count.plot(kind="bar", ax=ax2, color="#0ea5e9")
                ax2.set_ylabel("Count")
                bar_bytes = fig_to_bytes(fig2)
                plt.close(fig2)

                with open("_pie_tmp.png", "wb") as f:
                    f.write(pie_bytes.read())
                with open("_bar_tmp.png", "wb") as f:
                    f.write(bar_bytes.read())

                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Helvetica", "B", 18)
                pdf.cell(0, 12, "SaferCyber - Threat Detection Report", ln=True)

                pdf.set_font("Helvetica", "", 11)
                pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
                pdf.cell(0, 8, f"Model used: {model_name}", ln=True)
                pdf.ln(4)

                pdf.set_font("Helvetica", "B", 13)
                pdf.cell(0, 10, "Summary", ln=True)
                pdf.set_font("Helvetica", "", 11)
                pdf.cell(0, 8, f"Total records analyzed: {total_records}", ln=True)
                pdf.cell(0, 8, f"Benign: {benign_count}", ln=True)
                pdf.cell(0, 8, f"Threats detected: {threat_count}", ln=True)
                pdf.ln(4)

                pdf.set_font("Helvetica", "B", 13)
                pdf.cell(0, 10, "Attack Type Breakdown", ln=True)
                pdf.set_font("Helvetica", "", 11)
                for label, count in attack_count.items():
                    pdf.cell(0, 7, f"{label}: {count}", ln=True)

                pdf.ln(4)
                pdf.image("_bar_tmp.png", w=170)
                pdf.ln(4)
                pdf.image("_pie_tmp.png", w=120)

                pdf_bytes = bytes(pdf.output(dest="S"))

                st.download_button(
                    "Download PDF Report",
                    data=pdf_bytes,
                    file_name="safercyber_report.pdf",
                    mime="application/pdf",
                )

# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "SaferCyber — AI-Based Cyber Threat Detection Framework | "
    "Python · Streamlit · scikit-learn · XGBoost · SHAP | Developed by: Stavan Jha"
)