import sys
import os

# ── EXE / PyInstaller path fix ──────────────────────────────────────────────
# When frozen by PyInstaller, __file__ lives inside a temp _MEIPASS directory.
# We must resolve all relative file references (e.g. the CSV) against the
# directory that *contains* the exe, not the temp extraction dir.
if getattr(sys, 'frozen', False):
    # Running inside a PyInstaller bundle
    BASE_DIR = os.path.dirname(sys.executable)
    # Also tell matplotlib / sklearn to use a writable temp dir
    os.environ.setdefault('MPLCONFIGDIR', os.path.join(BASE_DIR, '.mplconfig'))
else:
    # Running normally with `python main.py` or `streamlit run main.py`
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def resource_path(relative: str) -> str:
    """Return the absolute path to a resource, works for both dev and PyInstaller."""
    return os.path.join(BASE_DIR, relative)

# ── Streamlit auto-launcher (only when run as a frozen exe) ─────────────────
if getattr(sys, 'frozen', False):

    import threading
    import time
    import webbrowser
    from streamlit.web import cli as stcli

    def open_browser():
        time.sleep(3)
        webbrowser.open("http://localhost:8501")

    threading.Thread(
        target=open_browser,
        daemon=True
    ).start()

    sys.argv = [
        "streamlit",
        "run",
        resource_path("main.py"),
        "--server.headless=true",
        "--server.port=8501"
    ]

    sys.exit(stcli.main())

# ────────────────────────────────────────────────────────────────────────────
# Everything below is IDENTICAL to the original code except the CSV path
# now goes through resource_path() so it works from any working directory.
# ────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.metrics import roc_curve, auc
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import plotly.express as px

# Page Config
st.set_page_config(page_title="IDS", layout="wide")
st.title("Intrusion Detection System")

# Constant for normal traffic label
NORMAL_LABEL = 11.0

# 1. DATA LOADING
@st.cache_data
def load_data():
    # resource_path() ensures the CSV is found whether running as script or exe
    csv_path = resource_path('NSL_KDD_Processed_compressed.csv.gz')
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.dropna()
    if 'duration' in df.columns:
        df['duration'] = pd.to_numeric(df['duration'], errors='coerce')
    df = df.dropna()
    # Always create traffic_type at load time so it's available everywhere
    df['traffic_type'] = df['outcome'].apply(lambda x: 'Normal' if x == NORMAL_LABEL else 'Malicious')
    return df

df = load_data()

# Session State Management
for key, default in [('model', None), ('X_test', None), ('y_test', None),
                      ('show_eda', False), ('scaler', None), ('pca', None)]:
    if key not in st.session_state:
        st.session_state[key] = default

# --- SECTION 1: COMPLETE EDA REPORT ---
st.header("1. Exploratory Data Analysis (EDA) Report")
if st.button("Show Complete EDA Report"):
    st.session_state.show_eda = True

if st.session_state.show_eda:
    # Normal vs Malicious Calculation
    st.subheader("Traffic Classification Analysis")
    traffic_counts = df['traffic_type'].value_counts()
    col_e1, col_e2 = st.columns([1, 2])
    with col_e1:
        st.write("**Traffic Summary Table**")
        traffic_percent = df['traffic_type'].value_counts(normalize=True) * 100
        traffic_summary = pd.DataFrame({"Count": traffic_counts, "Percentage (%)": traffic_percent.round(2)})
        st.dataframe(traffic_summary)

    with col_e2:
        fig_traffic, ax_traffic = plt.subplots(figsize=(8, 4))
        sns.barplot(x=traffic_counts.index,
                    y=traffic_counts.values,
                    hue=traffic_counts.index,
                    palette=['#2ecc71', '#e74c3c'],
                    legend=False,
                    ax=ax_traffic)
        ax_traffic.set_title("Distribution of Normal vs Malicious Traffic")
        st.pyplot(fig_traffic)
        plt.close(fig_traffic)

    # Missing Values Section
    st.subheader("Missing Values Analysis")
    missing_values = df.isnull().sum()
    missing_percent = (missing_values / len(df)) * 100
    missing_df = pd.DataFrame({
        "Missing Count": missing_values,
        "Missing Percentage (%)": missing_percent.round(2)
    })
    if missing_df["Missing Count"].sum() == 0:
        st.success("No Missing Values Found in the Data")
    else:
        st.dataframe(missing_df[missing_df["Missing Count"] > 0])

    # Duplicate Values Section
    st.subheader("Duplicate Values Analysis")
    duplicate_count = df.duplicated().sum()
    duplicate_percent = (duplicate_count / len(df)) * 100
    st.write(f"Total Duplicate Rows: {duplicate_count}")
    st.write(f"Duplicate Percentage: {duplicate_percent:.2f}%")

    # Variable Profiling
    st.subheader("Variable Analysis")
    var_to_show = st.selectbox("Select Variable to Profile", df.drop(columns=['traffic_type']).columns, key='var_selector')
    v_col1, v_col2 = st.columns([1, 2])
    with v_col1:
        st.write(f"**Stats for {var_to_show}**")
        st.write(df[var_to_show].describe())
    with v_col2:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(df[var_to_show], kde=True, bins=30, color='royalblue', ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    # Interactions & Correlations
    st.subheader("Interactions & Correlations")
    tab1, tab2 = st.tabs(["Correlation Matrix", "Interactions"])

    with tab1:
        fig_corr, ax_corr = plt.subplots(figsize=(12, 8))
        corr = df.select_dtypes(include=[np.number]).iloc[:, :20].corr()
        sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, ax=ax_corr)
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with tab2:
        st.write("**Feature Interaction Density**")
        col_x = st.selectbox("Select X axis", df.columns[:10], index=4)
        col_y = st.selectbox("Select Y axis", df.columns[:10], index=5)

        fig_hex, ax_hex = plt.subplots(figsize=(10, 7))
        hb = ax_hex.hexbin(df[col_x], df[col_y], gridsize=30, cmap='Blues', mincnt=1)
        fig_hex.colorbar(hb, ax=ax_hex, label='Frequency Density')
        ax_hex.set_xlabel(col_x)
        ax_hex.set_ylabel(col_y)
        ax_hex.set_title(f"Interactions : {col_x} vs {col_y}")
        st.pyplot(fig_hex)
        plt.close(fig_hex)

st.divider()

# --- SECTION 2: TRAINING (LOGISTIC REGRESSION WITH PCA) ---
st.header("2. Model Training")

n_components = st.slider("Select number of Principal Components", 2, 40, 20)

if st.button("Train IDS Model"):
    with st.spinner("Applying PCA and Training Model..."):
        # 1. Prepare Data
        X = df.drop(columns=['outcome', 'traffic_type'], errors='ignore')
        y_binary = df['outcome'].apply(lambda x: 1 if x != NORMAL_LABEL else 0)

        # 2. Train/Test Split FIRST (prevents data leakage)
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y_binary, test_size=0.3, random_state=42, stratify=y_binary
        )

        # 3. Scaling — fit on train only, transform both
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        # 4. Apply PCA — fit on train only, transform both
        pca = PCA(n_components=n_components)
        X_train = pca.fit_transform(X_train_scaled)
        X_test = pca.transform(X_test_scaled)

        explained = pca.explained_variance_ratio_.sum() * 100
        st.info(f"Variance explained by {n_components} components: {explained:.1f}%")

        # 5. Logistic Regression
        model = LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        )
        model.fit(X_train, y_train)

        train_accuracy = model.score(X_train, y_train)
        st.metric("Training Accuracy", f"{train_accuracy*100:.2f}%")

        # Save to session state
        st.session_state.model = model
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        st.session_state.scaler = scaler
        st.session_state.pca = pca

        st.success("Model trained successfully!")

        # Sigmoid Curve Visualization
        st.header("Sigmoid Function Visualization")
        st.write("The sigmoid function is the core of Logistic Regression, mapping any real-valued number into a value between 0 and 1.")

        z = np.linspace(-10, 10, 100)
        sigmoid = 1 / (1 + np.exp(-z))

        fig_sig, ax_sig = plt.subplots(figsize=(8, 4))
        ax_sig.plot(z, sigmoid, color='blue', linewidth=2, label='Sigmoid Curve')
        ax_sig.axhline(y=0.5, color='red', linestyle='--', label='Threshold (0.5)')
        ax_sig.set_title("Sigmoid Function")
        ax_sig.set_xlabel("z (Input)")
        ax_sig.set_ylabel("Probability")
        ax_sig.grid(True, alpha=0.3)
        ax_sig.legend()
        st.pyplot(fig_sig)
        plt.close(fig_sig)

        # 3D PCA Visualization (sampled for performance)
        st.subheader("3D Cluster Visualization")
        X_pca_3d = X_train[:, :3]
        sample_size = min(5000, len(X_pca_3d))
        sample_idx = np.random.choice(len(X_pca_3d), size=sample_size, replace=False)

        pca_df = pd.DataFrame(X_pca_3d[sample_idx], columns=['PC1', 'PC2', 'PC3'])
        pca_df['Status'] = pd.Series(y_train.values[sample_idx]).map({0: 'Normal', 1: 'Malicious'})

        fig_3d = px.scatter_3d(
            pca_df, x='PC1', y='PC2', z='PC3',
            color='Status',
            color_discrete_map={'Normal': '#2ecc71', 'Malicious': '#e74c3c'},
            opacity=0.6,
            title="3D Projection"
        )
        fig_3d.update_traces(marker=dict(size=3))
        st.plotly_chart(fig_3d, width='stretch')

st.divider()

# --- SECTION 3: TESTING & EVALUATION ---
st.header("3. IDS Testing & Evaluation")
if st.session_state.model is not None:
    if st.button("Run Test & Evaluation"):
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        y_pred = model.predict(X_test)

        st.metric("Test Accuracy Score", f"{accuracy_score(y_test, y_pred)*100:.2f}%")

        col_res1, col_res2 = st.columns([1, 1])
        with col_res1:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            tn, fp, fn, tp = cm.ravel()
            labels = np.array([[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]])

            fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=labels, fmt="", cmap='Blues', cbar=True,
                        xticklabels=['Normal', 'Malicious'],
                        yticklabels=['Normal', 'Malicious'],
                        ax=ax_cm)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with col_res2:
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, target_names=['Normal', 'Malicious'], output_dict=True)
            st.dataframe(pd.DataFrame(report).transpose())

        # ROC Curve
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        st.subheader("ROC Curve")
        fig_roc, ax_roc = plt.subplots()
        ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
        ax_roc.plot([0, 1], [0, 1], linestyle='--')
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("Receiver Operating Characteristic")
        ax_roc.legend()
        st.pyplot(fig_roc)
        plt.close(fig_roc)

        # Feature Importance Ranking
        st.subheader("Feature Importance Ranking")
        feature_names = [f"PC{i+1}" for i in range(X_test.shape[1])]
        importance = np.abs(model.coef_[0])

        feature_importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        }).sort_values(by="Importance", ascending=False)

        top_features = feature_importance_df.head(15)
        st.dataframe(top_features)

        fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
        ax_imp.barh(top_features["Feature"], top_features["Importance"])
        ax_imp.invert_yaxis()
        ax_imp.set_title("Top 15 Most Important Features")
        ax_imp.set_xlabel("Coefficient Magnitude")
        st.pyplot(fig_imp)
        plt.close(fig_imp)

else:
    st.info("Please train the model first")
