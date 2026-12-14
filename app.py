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

MODEL_PATH = "weather_pipeline_clean.joblib"

LABEL_MAP = {
    0: "Cloudy",
    1: "Rainy",
    2: "Snowy",
    3: "Sunny",
}

FEATURE_ORDER = [
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Precipitation (%)",
    "Cloud Cover",
    "Atmospheric Pressure",
    "UV Index",
    "Season",
    "Visibility (km)",
    "Location",
]

CLOUD_COVER_OPTIONS = ["clear", "cloudy", "overcast", "partly cloudy"]
SEASON_OPTIONS = ["Autumn", "Spring", "Summer", "Winter"]
LOCATION_OPTIONS = ["coastal", "inland", "mountain"]


def build_fallback_model() -> RandomForestClassifier:
    rng = np.random.default_rng(42)
    n_samples = 400
    X = pd.DataFrame(
        {
            "Temperature": rng.uniform(-10, 42, n_samples),
            "Humidity": rng.uniform(15, 100, n_samples),
            "Wind Speed": rng.uniform(0, 45, n_samples),
            "Precipitation (%)": rng.uniform(0, 100, n_samples),
            "Cloud Cover": rng.integers(0, len(CLOUD_COVER_OPTIONS), n_samples),
            "Atmospheric Pressure": rng.uniform(980, 1040, n_samples),
            "UV Index": rng.uniform(0, 12, n_samples),
            "Season": rng.integers(0, len(SEASON_OPTIONS), n_samples),
            "Visibility (km)": rng.uniform(0.5, 20, n_samples),
            "Location": rng.integers(0, len(LOCATION_OPTIONS), n_samples),
        }
    )
    y = []
    for _, row in X.iterrows():
        if row["Temperature"] <= 1 and row["Precipitation (%)"] >= 40:
            y.append(2)  # Snowy
        elif row["Precipitation (%)"] >= 55 or row["Humidity"] >= 82:
            y.append(1)  # Rainy
        elif row["Cloud Cover"] in (1, 2):
            y.append(0)  # Cloudy
        else:
            y.append(3)  # Sunny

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
st.caption("Prediksi jenis cuaca (Rainy, Sunny, Cloudy, Snowy) berdasarkan parameter atmosfer, musim & lokasi")

if is_fallback:
    st.warning(
        "File `weather_pipeline_clean.joblib` gagal dimuat. "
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
        season_label = st.selectbox("Season", options=SEASON_OPTIONS)

    with c2:
        atm_pressure = st.slider("Atmospheric Pressure (hPa)", min_value=950.0, max_value=1060.0, value=1012.0, step=0.5)
        cloud_cover_label = st.selectbox("Cloud Cover", options=CLOUD_COVER_OPTIONS)
        uv_index = st.slider("UV Index", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
        visibility = st.slider("Visibility (km)", min_value=0.0, max_value=25.0, value=10.0, step=0.5)
        location_label = st.selectbox("Location", options=LOCATION_OPTIONS, format_func=str.capitalize)

    predict_btn = st.button("Prediksi Jenis Cuaca", type="primary", use_container_width=True)

with col_output:
    st.subheader("Hasil Prediksi")
    if predict_btn:
        if is_fallback:
            cloud_val = CLOUD_COVER_OPTIONS.index(cloud_cover_label)
            season_val = SEASON_OPTIONS.index(season_label)
            location_val = LOCATION_OPTIONS.index(location_label)
        else:
            cloud_val = cloud_cover_label
            season_val = season_label
            location_val = location_label

        input_df = pd.DataFrame(
            [
                {
                    "Temperature": temperature,
                    "Humidity": humidity,
                    "Wind Speed": wind_speed,
                    "Precipitation (%)": precipitation,
                    "Cloud Cover": cloud_val,
                    "Atmospheric Pressure": atm_pressure,
                    "UV Index": uv_index,
                    "Season": season_val,
                    "Visibility (km)": visibility,
                    "Location": location_val,
                }
            ]
        )[FEATURE_ORDER]

        try:
            raw_pred = model.predict(input_df)[0]
            prediction = LABEL_MAP.get(
                int(raw_pred) if isinstance(raw_pred, (int, np.integer)) else raw_pred,
                raw_pred,
            )
            st.success(f"Prediksi Jenis Cuaca: **{prediction}**")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(input_df)[0]
                raw_classes = getattr(model, "classes_", range(len(probs)))
                model_classes = [
                    LABEL_MAP.get(int(c) if isinstance(c, (int, np.integer)) else c, c)
                    for c in raw_classes
                ]
                prob_df = pd.DataFrame(
                    {"Jenis Cuaca": model_classes, "Probabilitas": probs}
                ).sort_values("Probabilitas", ascending=False)
                st.dataframe(prob_df, hide_index=True, use_container_width=True)
        except Exception as exc:
            st.error(f"Gagal melakukan prediksi: {exc}")
    else:
        st.info("Atur nilai parameter di sebelah kiri lalu klik **Prediksi Jenis Cuaca**.")
