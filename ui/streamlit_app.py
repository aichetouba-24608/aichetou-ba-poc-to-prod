"""User interface (Streamlit) for the tag prediction API.

The interface never loads the models itself: it calls the API.
So when a new model version is published, it appears here automatically.

Run locally (API must be running on port 8000):
    streamlit run ui/streamlit_app.py
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Stack Overflow tag predictor", page_icon="🏷️")
st.title("🏷️ Stack Overflow tag predictor")
st.caption("POC to Prod project by Aichetou Alioune Ba, EPF Montpellier")


@st.cache_data(ttl=60)
def get_models():
    r = requests.get(f"{API_URL}/models", timeout=60)
    r.raise_for_status()
    return r.json()


try:
    models = get_models()
except requests.RequestException:
    st.error(f"The API is not reachable at {API_URL}. It may be waking up (free hosting): retry in a minute.")
    st.stop()

labels = {m["id"]: f"{m['id']}{'  (latest)' if m['latest'] else ''}  ·  "
                   f"accuracy {m['metrics']['accuracy']:.3f}" for m in models}
model_id = st.selectbox("Model", list(labels), format_func=labels.get)
k = st.slider("Number of suggested tags", 1, 5, 3)
threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.05,
                      help="Below this probability, the prediction is flagged as uncertain")

tab_one, tab_file, tab_metrics = st.tabs(["One question", "Batch (CSV file)", "Compare models"])

with tab_one:
    title = st.text_input("Question title", "How to parse JSON in python")
    if st.button("Predict tags", type="primary") and title.strip():
        r = requests.post(f"{API_URL}/predict", json={"titles": [title], "model": model_id, "k": k, "threshold": threshold}, timeout=60)
        if r.ok:
            result = r.json()["results"][0]
            if result["confident"]:
                st.success(f"Predicted tag: **{result['predicted_tag']}**")
            else:
                st.warning(f"Uncertain: best probability {result['predictions'][0]['probability']:.2f} "
                           f"is below the threshold {threshold:.2f}. The suggestions below should be checked.")
            preds = pd.DataFrame(result["predictions"])
            st.dataframe(preds, hide_index=True, width="stretch")
            st.bar_chart(preds.set_index("tag")["probability"])
        else:
            st.error(r.json().get("detail", r.text))

with tab_file:
    st.write("Upload a CSV file with a **title** column. You get the same file back with the predicted tags.")
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded is not None and st.button("Predict the file", type="primary"):
        r = requests.post(f"{API_URL}/predict/file", files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                          data={"model": model_id, "k": k, "threshold": threshold}, timeout=300)
        if r.ok:
            out = pd.read_csv(pd.io.common.StringIO(r.text))
            n_unc = int((~out["confident"]).sum())
            st.success(f"Done: {len(out)} titles, {n_unc} uncertain (probability < {threshold:.2f})")
            st.dataframe(out.head(50), width="stretch")
            st.download_button("Download predictions.csv", r.content, "predictions.csv", "text/csv")
        else:
            st.error(r.json().get("detail", r.text))

with tab_metrics:
    st.write("Metrics of every model version, measured on its test set.")
    table = pd.DataFrame([{"model": m["id"], "latest": m["latest"], "trained on": m["n_train"],
                           "created": m["created_at"][:16].replace("T", " "), **m["metrics"]} for m in models])
    st.dataframe(table, hide_index=True, width="stretch")
    st.bar_chart(table.set_index("model")[["accuracy", "macro_f1", "top3_accuracy"]], stack=False)
