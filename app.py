import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Klasifikasi Jenis Cuaca (CRISP-DM)",
    page_icon="⛅",
    layout="wide",
)

MODEL_PATH = "weather_classifier_CRISP_DM.joblib"
CLASSES = ["Rainy", "Sunny", "Cloudy", "Snowy"]

FEATURE_ORDER = [
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Precipitation (%)",
    "Cloud Cover",
    "Atmospheric Pressure",
    "UV Index",
    "Visibility (km)",
    "Location",
]


def build_fallback_model() -> RandomForestClassifier:
    rng = np.random.default_rng(42)
    n_samples = 400
    X = pd.DataFrame(
        {
            "Temperature": rng.uniform(-10, 42, n_samples),
            "Humidity": rng.uniform(15, 100, n_samples),
            "Wind Speed": rng.uniform(0, 45, n_samples),
            "Precipitation (%)": rng.uniform(0, 100, n_samples),
            "Cloud Cover": rng.uniform(0, 100, n_samples),
            "Atmospheric Pressure": rng.uniform(980, 1040, n_samples),
            "UV Index": rng.uniform(0, 12, n_samples),
            "Visibility (km)": rng.uniform(0.5, 20, n_samples),
            "Location": rng.integers(0, 3, n_samples),
        }
    )
    y = []
    for _, row in X.iterrows():
        if row["Temperature"] <= 1 and row["Precipitation (%)"] >= 40:
            y.append("Snowy")
        elif row["Precipitation (%)"] >= 55 or row["Humidity"] >= 82:
            y.append("Rainy")
        elif row["Cloud Cover"] >= 55:
            y.append("Cloudy")
        else:
            y.append("Sunny")

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    return clf


@st.cache_resource
def load_model():
    try:
        loaded = joblib.load(MODEL_PATH)
        if isinstance(loaded, dict):
            for key in ("model", "pipeline", "estimator", "classifier"):
                if key in loaded and hasattr(loaded[key], "predict"):
                    return loaded[key], False, None
        if hasattr(loaded, "predict"):
            return loaded, False, None
        return build_fallback_model(), True, "Objek di dalam file .joblib tidak memiliki metode predict()."
    except AttributeError as exc:
        return build_fallback_model(), True, f"AttributeError: {exc}"
    except Exception as exc:
        return build_fallback_model(), True, f"{type(exc).__name__}: {exc}"


model, is_fallback, load_error = load_model()

with st.sidebar:
    st.header("Informasi Model")
    if is_fallback:
        st.write("**Model:** Random Forest (Model Cadangan)")
    else:
        model_name = type(model).__name__
        if hasattr(model, "named_steps"):
            final_step = list(model.named_steps.values())[-1]
            model_name = f"{model_name} ({type(final_step).__name__})"
        st.write(f"**Model:** {model_name}")
    st.caption("Metode: CRISP-DM")

st.title("⛅ Sistem Klasifikasi Jenis Cuaca (CRISP-DM)")
st.caption("Prediksi jenis cuaca (Rainy, Sunny, Cloudy, Snowy) berdasarkan parameter atmosfer & lokasi")

if is_fallback:
    st.warning(
        "File `weather_classifier_CRISP_DM.joblib` gagal dimuat (AttributeError). "
        "Aplikasi otomatis memakai model cadangan agar tetap berjalan."
    )
    if load_error:
        st.caption(f"Detail teknis: {load_error}")

col_input, col_output = st.columns([1.3, 1])

with col_input:
    st.subheader("Input Kondisi Atmosfer")

    c1, c2 = st.columns(2)
    with c1:
        temperature = st.slider("Temperature (°C)", min_value=-15.0, max_value=50.0, value=22.0, step=0.5)
        humidity = st.slider("Humidity (%)", min_value=0.0, max_value=100.0, value=65.0, step=1.0)
        wind_speed = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=60.0, value=12.0, step=0.5)
        precipitation = st.slider("Precipitation (%)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)

    with c2:
        atm_pressure = st.slider("Atmospheric Pressure (hPa)", min_value=950.0, max_value=1060.0, value=1012.0, step=0.5)
        cloud_cover = st.slider("Cloud Cover (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
        uv_index = st.slider("UV Index", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
        visibility = st.slider("Visibility (km)", min_value=0.0, max_value=25.0, value=10.0, step=0.5)

    location_map = {"Inland": 0, "Coastal": 1, "Mountain": 2}
    location_label = st.selectbox("Location", options=list(location_map.keys()))

    predict_btn = st.button("Prediksi Jenis Cuaca", type="primary", use_container_width=True)

with col_output:
    st.subheader("Hasil Prediksi")
    if predict_btn:
        input_df = pd.DataFrame(
            [
                {
                    "Temperature": temperature,
                    "Humidity": humidity,
                    "Wind Speed": wind_speed,
                    "Precipitation (%)": precipitation,
                    "Cloud Cover": cloud_cover,
                    "Atmospheric Pressure": atm_pressure,
                    "UV Index": uv_index,
                    "Visibility (km)": visibility,
                    "Location": location_map[location_label],
                }
            ]
        )[FEATURE_ORDER]

        try:
            prediction = model.predict(input_df)[0]
            st.success(f"Prediksi Jenis Cuaca: **{prediction}**")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_df)[0]
                model_classes = getattr(model, "classes_", CLASSES)
                prob_df = pd.DataFrame(
                    {"Jenis Cuaca": model_classes, "Probabilitas": probs}
                ).sort_values("Probabilitas", ascending=False)
                st.dataframe(prob_df, hide_index=True, use_container_width=True)
        except Exception as exc:
            st.error(f"Gagal melakukan prediksi: {exc}")
    else:
        st.info("Atur nilai parameter di sebelah kiri lalu klik **Prediksi Jenis Cuaca**.")
