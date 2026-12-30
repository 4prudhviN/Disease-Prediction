"""Streamlit interface for the CodeAlpha disease prediction project."""
import pandas as pd
import streamlit as st

from model import load_dataset, predict_sample, train_and_evaluate

st.set_page_config(page_title="Disease Prediction | CodeAlpha", page_icon="🩺", layout="wide")

st.title("🩺 Disease Prediction from Medical Data")
st.caption("CodeAlpha Machine Learning Internship • Educational ML demonstration")

st.warning(
    "For learning purposes only. This model is not a medical device and must not be "
    "used to diagnose, screen, or make treatment decisions. Consult a qualified clinician."
)

@st.cache_resource
def get_training(model_name: str):
    return train_and_evaluate(model_name)

with st.sidebar:
    st.header("Model settings")
    model_name = st.selectbox("Choose classifier", ["Random Forest", "Logistic Regression"])
    st.info("Dataset: Wisconsin Diagnostic Breast Cancer (WDBC), included with scikit-learn.")

result = get_training(model_name)

st.subheader("Model performance")
metric_cols = st.columns(5)
metric_labels = [
    ("Accuracy", "accuracy"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1-score", "f1"),
    ("ROC-AUC", "roc_auc"),
]
for col, (label, key) in zip(metric_cols, metric_labels):
    col.metric(label, f"{result.metrics[key]:.3f}")

left, right = st.columns(2)
with left:
    st.markdown("#### Confusion matrix")
    st.dataframe(
        pd.DataFrame(
            result.confusion,
            index=["Actual malignant", "Actual benign"],
            columns=["Predicted malignant", "Predicted benign"],
        ),
        use_container_width=True,
    )
with right:
    st.markdown("#### Classification report")
    report_df = pd.DataFrame(result.report).T
    st.dataframe(report_df.round(3), use_container_width=True)

st.divider()
st.subheader("Try a sample prediction")
st.write(
    "Adjust the 30 numeric measurements below. Values are based on the WDBC feature "
    "definitions; the prefilled values are taken from a real dataset row."
)

X, _, feature_names = load_dataset()
sample = X.iloc[0].to_dict()

with st.form("prediction_form"):
    st.markdown("##### Tumor measurements")
    input_values = {}
    cols = st.columns(3)
    for i, feature in enumerate(feature_names):
        with cols[i % 3]:
            input_values[feature] = st.number_input(
                feature.replace("_", " "),
                min_value=0.0,
                value=float(sample[feature]),
                format="%.5f",
                help=f"Dataset feature: {feature}",
            )
    submitted = st.form_submit_button("Predict sample", type="primary")

if submitted:
    prediction = predict_sample(result.model, input_values)
    st.subheader(f"Model output: {prediction['label']}")
    p1, p2 = st.columns(2)
    p1.metric("Estimated benign probability", f"{prediction['benign_probability']:.1%}")
    p2.metric("Estimated malignant probability", f"{prediction['malignant_probability']:.1%}")
    st.caption(
        "These are model probabilities for this dataset and are not a clinical risk estimate."
    )

with st.expander("About the dataset and features"):
    st.write(
        "The WDBC dataset contains measurements computed from digitized images of "
        "fine needle aspirate (FNA) samples of breast masses. The target classes are "
        "malignant and benign. Features describe characteristics such as radius, "
        "texture, perimeter, area, smoothness, and related measurements."
    )
    st.write("The app uses all 30 numeric features supplied by scikit-learn.")
