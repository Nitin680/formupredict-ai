import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="FormuPredict AI", page_icon="💊")
st.title("💊 FormuPredict AI")
st.write("Predict tablet quality from formulation parameters.")
st.caption("Note: This version uses a demo (synthetic) dataset for illustration.")

FEATURES = ["binder_%", "disintegrant_%", "compression_force"]
models = joblib.load("model.pkl")
df = pd.read_csv("formulation.csv")

tab1, tab2, tab3 = st.tabs(["Predict", "Model Performance", "Batch Prediction (CSV)"])

# ---------- Tab 1: Single prediction ----------
with tab1:
    binder = st.slider("Binder (%)", 1.0, 5.0, 3.0, 0.1)
    disint = st.slider("Disintegrant (%)", 2.0, 8.0, 5.0, 0.1)
    force = st.slider("Compression force (kN)", 5.0, 20.0, 12.0, 0.5)

    if st.button("Predict"):
        inp = pd.DataFrame([[binder, disint, force]], columns=FEATURES)
        hardness = models["hardness"].predict(inp)[0]
        dtime = models["disintegration_time"].predict(inp)[0]

        st.subheader("Predicted Output")
        col1, col2 = st.columns(2)
        col1.metric("Hardness", f"{hardness:.2f}")
        col2.metric("Disintegration time", f"{dtime:.1f} sec")

    with st.expander("View training data"):
        st.dataframe(df)

# ---------- Tab 2: Model performance ----------
with tab2:
    target = st.selectbox("Select target", ["hardness", "disintegration_time"])
    X = df[FEATURES]
    y = df[target]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = models[target].predict(X_test)

    c1, c2 = st.columns(2)
    c1.metric("MAE (lower is better)", f"{mean_absolute_error(y_test, pred):.3f}")
    c2.metric("R² (closer to 1 is better)", f"{r2_score(y_test, pred):.3f}")

    fig, ax = plt.subplots()
    ax.scatter(y_test, pred)
    low = min(y_test.min(), pred.min())
    high = max(y_test.max(), pred.max())
    ax.plot([low, high], [low, high], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(f"Predicted vs Actual: {target}")
    ax.legend()
    st.pyplot(fig)
    st.caption("The closer the points are to the red line, the more accurate the model.")

# ---------- Tab 3: Batch prediction ----------
with tab3:
    st.write("Your CSV file must contain these columns: " + ", ".join(FEATURES))
    file = st.file_uploader("Upload CSV file", type="csv")
    if file:
        new = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            new["pred_hardness"] = models["hardness"].predict(new[FEATURES]).round(2)
            new["pred_disintegration_time"] = models["disintegration_time"].predict(new[FEATURES]).round(1)
            st.dataframe(new)
            st.download_button(
                "Download results",
                new.to_csv(index=False),
                "predictions.csv",
                "text/csv",
            )