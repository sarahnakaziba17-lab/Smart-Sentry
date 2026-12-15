"""Maintenance Smart-Sentry: operator dashboard.

Self-contained: it reads the tracker CSV, trains the models when it starts
and caches them. No .pkl files are needed, so it cannot fail because of
a pickle or library-version mismatch.

Run:   streamlit run app.py
Needs: app.py and the tracker CSV (e.g. "dataset (1).csv") in the same folder,
       in the same folder.
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

# set_page_config must be the first Streamlit call
st.set_page_config(page_title="Maintenance Smart-Sentry", layout="wide")

REQUIRED = ["Gap No.", "Problem", "Root Cause", "Root cause category", "Action"]
CONF_THRESHOLD = 0.50


# ---------------------------------------------------------------- text + data
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text.strip()


def find_csv():
    """Return the bytes of the first CSV next to app.py (or in /content) that holds the tracker."""
    here = Path(__file__).resolve().parent
    folders = [here, Path.cwd(), Path("/content")]
    seen = set()
    for folder in folders:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.csv")):
            if p in seen:
                continue
            seen.add(p)
            try:
                data = p.read_bytes()
            except OSError:
                continue
            if b"Gap No" in data[:20000]:
                return p.name, data
    return None, None


def build_dataframe(raw_bytes):
    """Find the 'Gap No.' header row, rebuild the table and clean it."""
    raw = pd.read_csv(io.BytesIO(raw_bytes), header=None, dtype=str, keep_default_na=True)

    header_idx = None
    for i in range(min(len(raw), 100)):
        if raw.iloc[i].astype(str).str.contains("Gap No", regex=False).any():
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not find the header row containing 'Gap No.' in the CSV.")

    df = raw.iloc[header_idx + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_idx]]
    df = df.loc[:, [c for c in df.columns if c.lower() != "nan"]]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"The CSV is missing required columns: {missing}")

    for col in ["Problem", "Root Cause", "Action", "Root cause category"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df = df[df["Gap No."].notna() & (df["Problem"] != "") & (df["Root cause category"] != "")]
    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError("No incident rows were found after cleaning the CSV.")

    df["cleaned_problem"] = df["Problem"].apply(clean_text)
    df["cleaned_cause"] = df["Root Cause"].apply(clean_text)
    df["input_features"] = (df["cleaned_problem"] + " " + df["cleaned_cause"]).str.strip()
    return df


@st.cache_resource(show_spinner="Preparing the models...")
def load_and_train(raw_bytes):
    df = build_dataframe(raw_bytes)

    # Plain Python/NumPy objects avoid pandas-version indexing problems in scikit-learn
    X_text = df["input_features"].tolist()
    y = np.asarray(df["Root cause category"].tolist(), dtype=object)

    vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
    X_vec = vectorizer.fit_transform(X_text)

    # Calibrated Linear SVM (gives a probability-like confidence); falls back to
    # Logistic Regression if a class is too small to calibrate.
    min_count = int(pd.Series(y).value_counts().min())
    classifier = None
    if min_count >= 2:
        try:
            base = LinearSVC(class_weight="balanced", C=0.5, random_state=42)
            classifier = CalibratedClassifierCV(estimator=base, cv=min(5, min_count))
            classifier.fit(X_vec, y)
        except Exception:
            classifier = None
    if classifier is None:
        classifier = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000)
        classifier.fit(X_vec, y)

    case_matrix = vectorizer.transform(X_text)
    return vectorizer, classifier, df, case_matrix


def card():
    """Bordered container (needs Streamlit >= 1.29); plain container on older versions."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def fmt_downtime(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "not recorded"
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return "not recorded"
    return f"{text} minutes"


def top_cases(sims, df, k=3, hide_duplicates=False):
    order = np.argsort(sims)[::-1]
    picks, seen = [], set()
    for idx in order:
        if sims[idx] <= 0:
            break
        if hide_duplicates:
            key = (df.iloc[idx]["cleaned_problem"], clean_text(df.iloc[idx]["Action"]))
            if key in seen:
                continue
            seen.add(key)
        picks.append(idx)
        if len(picks) == k:
            break
    return picks


# ------------------------------------------------------------------------- UI
st.title("🛠️ Maintenance Smart-Sentry (Operator Dashboard)")
st.write(
    "Enter what went wrong below to identify the likely failure type and see how "
    "similar issues were resolved in the past."
)
st.info(
    "⚠️ **Safety Notice**: Always follow standard safety protocols. "
    "Verify the recommended actions before touching any machinery."
)

# Data source: the tracker CSV must sit next to app.py (or in /content on Colab).
# NOTE: no st.file_uploader on purpose. Its JavaScript is lazy-loaded and fails with
# "Failed to fetch dynamically imported module" behind localtunnel-style proxies.
csv_name, csv_bytes = find_csv()
with st.sidebar:
    st.header("Settings")
    hide_dups = st.checkbox("Hide duplicate cases in the top 3", value=False)

if csv_bytes is None:
    st.error(
        "No tracker CSV was found. Put the CSV (the file with the 'Gap No.' header) in the "
        "same folder as app.py (on Colab: /content), then reload this page."
    )
    st.stop()

try:
    vectorizer, classifier, df, case_matrix = load_and_train(csv_bytes)
except Exception as exc:
    st.error(f"Could not load the data or train the models: {exc}")
    st.stop()

with st.sidebar:
    st.caption(f"Loaded **{csv_name}**: {len(df)} incidents, {df['Problem'].nunique()} unique problem texts.")

user_query = st.text_input(
    "What is the current machine problem or symptom?",
    value="Frozen Filler HMI screen",
    help="Describe the issue in simple terms (e.g. 'valve leak', 'sensor fault', 'belt slipped').",
)

if not user_query.strip():
    st.info("Type a problem description to see a diagnosis.")
    st.stop()

q_vec = vectorizer.transform([clean_text(user_query)])
if q_vec.nnz == 0:
    st.warning(
        "None of the words in your description appear in the historical records, so the system "
        "cannot give a reliable answer. Try describing the symptom with other words."
    )
    st.stop()

probabilities = classifier.predict_proba(q_vec)[0]
best = int(np.argmax(probabilities))
pred_category = classifier.classes_[best]
confidence = float(probabilities[best])

st.markdown("---")
st.subheader("🎯 Recommended Diagnosis")
col1, col2 = st.columns(2)
col1.metric("Estimated Category of Failure", str(pred_category))
col2.metric("System Confidence Score", f"{confidence:.1%}")

if confidence < CONF_THRESHOLD:
    st.warning("⚠️ **Low Confidence**: The system is not very sure about this prediction. Proceed with extra caution.")
else:
    st.success("✅ **High Confidence**: This matches standard historical incident patterns.")

st.markdown("---")
st.subheader("📚 Top 3 Similar Historical Cases & Solutions")

sims = cosine_similarity(q_vec, case_matrix).ravel()
picks = top_cases(sims, df, k=3, hide_duplicates=hide_dups)

if not picks:
    st.info("No similar historical cases were found for this description.")
for rank, idx in enumerate(picks, start=1):
    row = df.iloc[idx]
    st.markdown(f"### Case {rank} (Similarity Match: {sims[idx]:.1%})")
    tile = card()
    tile.write(f"**🚨 Reported Problem:** {row['Problem']}")
    tile.write(f"**🔍 Identified Root Cause:** {row['Root Cause'] or 'not recorded'}")
    tile.write(f"**🔧 Corrective Action Taken:** {row['Action'] or 'not recorded'}")
    tile.write(f"⏱️ **Historical Downtime:** {fmt_downtime(row.get('Down time (Mins)'))}")
