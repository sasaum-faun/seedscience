import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import time

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Onion Seed Quality Predictor",
    page_icon="🧅",
    layout="wide"
)

# --- CUSTOM CSS UNTUK TAMPILAN MENARIK ---
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .predict-header {
        color: #2E7D32;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD DATA & MODEL ---
@st.cache_resource
def load_and_train():
    df = pd.read_csv('onion_seed_quality_dataset.csv')
    le = LabelEncoder()
    df['Seed_Color_Encoded'] = le.fit_transform(df['Seed_Color'])
    
    features = [
        'Seed_Weight (mg)', 'Seed_Size (mm)', 'Seed_Color_Encoded', 
        'Moisture_Content (%)', 'Genetic_Marker_1', 'Genetic_Marker_2', 
        'Soil_pH', 'Temperature (°C)', 'Humidity (%)', 'Germination_Rate (%)'
    ]
    X = df[features]
    y = df['Seed_Quality']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, le, df

model, le, raw_data = load_and_train()

# --- HEADER SECTION ---
st.markdown("<h1 style='text-align: center; color: #4F6367;'>🌱 AI Smart Onion Seed Quality</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Sistem cerdas berbasis Machine Learning untuk menentukan standar kualitas benih bawang merah.</p>", unsafe_allow_html=True)
st.divider()

# --- LAYOUT UTAMA ---
col1, col2 = st.columns([1, 2], gap="large")

with col1:
    st.markdown("### 📥 Input Parameter")
    with st.container():
        st.info("Sesuaikan parameter fisik dan lingkungan di bawah ini:")
        
        # Group 1: Fisik Benih
        with st.expander("🔬 Karakteristik Fisik", expanded=True):
            weight = st.number_input('Seed Weight (mg)', 2.0, 4.0, 3.0)
            size = st.number_input('Seed Size (mm)', 1.5, 3.0, 2.2)
            color = st.selectbox('Seed Color', le.classes_)
            moisture = st.slider('Moisture (%)', 7.0, 10.0, 8.5)
        
        # Group 2: Faktor Eksternal
        with st.expander("🌍 Lingkungan & Genetik"):
            ph = st.slider('Soil pH', 6.0, 8.0, 7.0)
            temp = st.slider('Temperature (°C)', 20.0, 35.0, 25.0)
            hum = st.slider('Humidity (%)', 50.0, 80.0, 65.0)
            germ = st.slider('Germination Rate (%)', 50.0, 100.0, 85.0)
            m1 = st.toggle('Genetic Marker 1', value=True)
            m2 = st.toggle('Genetic Marker 2', value=False)

    predict_btn = st.button("Analisis Kualitas Benih")

# --- PROSES PREDIKSI ---
with col2:
    st.markdown("### 📊 Hasil Prediksi & Analisis")
    
    if predict_btn:
        with st.spinner('Sedang menganalisis data...'):
            time.sleep(1) # Efek loading
            
            # Prepare Input
            color_enc = le.transform([color])[0]
            input_data = pd.DataFrame([[
                weight, size, color_enc, moisture, 
                1 if m1 else 0, 1 if m2 else 0,
                ph, temp, hum, germ
            ]], columns=model.feature_names_in_)
            
            # Predict
            prediction = model.predict(input_data)[0]
            probs = model.predict_proba(input_data)[0]
            classes = model.classes_
            
            # UI Hasil
            res_col1, res_col2 = st.columns([1, 1])
            
            with res_col1:
                if prediction == 'High':
                    st.success(f"## Kualitas: {prediction}")
                    st.write("✅ Benih layak untuk dipasarkan dan ditanam.")
                elif prediction == 'Medium':
                    st.warning(f"## Kualitas: {prediction}")
                    st.write("⚠️ Benih cukup baik, namun perlu perhatian ekstra.")
                else:
                    st.error(f"## Kualitas: {prediction}")
                    st.write("❌ Benih tidak memenuhi standar kualitas.")
            
            with res_col2:
                # Menampilkan Probabilitas
                prob_df = pd.DataFrame({'Kategori': classes, 'Tingkat Keyakinan (%)': probs * 100})
                st.bar_chart(prob_df.set_index('Kategori'))

    else:
        st.write("Silakan klik tombol **Analisis Kualitas Benih** untuk melihat hasil.")
        # Tampilkan gambar ilustrasi bawang yang menarik di sini
        st.image("https://cdn.mos.cms.futurecdn.net/K2cFkPhY2gzQE9DGXvuj4j-1600-80.jpg.webp")

# --- FOOTER / ANALISIS DATA ---
st.divider()
with st.expander("📂 Lihat Data Historis Benih"):
    st.dataframe(raw_data.head(10), use_container_width=True)