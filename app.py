import streamlit as st
import pickle
import numpy as np

# 1. Konfigurasi Tampilan Halaman Web (Wajib diletakkan paling atas)
st.set_page_config(page_title="Prediksi Risiko Diabetes", layout="wide", page_icon="🩺")

# 2. Setup Memory (Session State) untuk Navigasi
if 'halaman' not in st.session_state:
    st.session_state['halaman'] = 'awal'

# Fungsi pengubah rute halaman
def pindah_ke_form():
    st.session_state['halaman'] = 'utama'

def pindah_ke_awal():
    st.session_state['halaman'] = 'awal'

# ==========================================
# BAGIAN 1: TAMPILAN AWAL (LANDING PAGE)
# ==========================================
if st.session_state['halaman'] == 'awal':
    st.title("Selamat Datang di Portal Skrining Diabetes 🩺")
    st.markdown("---")
    
    # Penjelasan singkat tentang diabetes
    st.subheader("Apa itu Diabetes Melitus?")
    st.write("Diabetes adalah gangguan metabolik kronis yang ditandai dengan tingginya kadar gula darah. Jika dibiarkan tanpa penanganan, kondisi ini dapat memicu komplikasi serius seperti penyakit jantung, stroke, hingga kerusakan saraf.")
    
    st.subheader("Tentang Web Ini")
    st.write("Web ini dikembangkan menggunakan pemodelan *Machine Learning* (Algoritma Logistic Regression) untuk mendeteksi tingkat probabilitas risiko diabetes Kmu secara dini. Prediksi dilakukan dengan menganalisis pola dari data Behavioral Risk Factor Surveillance System (BRFSS).")
    
    st.info("💡Hasil dari sistem ini bersifat skrining prediktif untuk kewaspadaan dini, bukan sebagai pengganti diagnosis medis resmi dari dokter.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Tombol Eksekusi untuk masuk ke Form
    st.button("Mulai Skrining Kesehatan ➔", on_click=pindah_ke_form, type="primary", use_container_width=True)

# ==========================================
# BAGIAN 2: TAMPILAN UTAMA (FORM INPUT)
# ==========================================
elif st.session_state['halaman'] == 'utama':
    # Tombol kembali di pojok kiri atas
    st.button("⬅️ Kembali ke Halaman Awal", on_click=pindah_ke_awal)
    
    # Load Model dan Scaler
    with open('model_diabetes_terbaik.pkl', 'rb') as file:
        paket_web = pickle.load(file)
        model = paket_web['model']
        scaler = paket_web['scaler'] 

    st.title("🩺 Form Deteksi Dini Risiko Diabetes")
    st.write("Silakan lengkapi data klinis dan gaya hidup Kmu di bawah ini.")
    st.markdown("---")

    # Membuat Form Input Data
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Indikator Klinis")
        high_bp = st.selectbox("Tekanan Darah Tinggi?", ["Tidak", "Ya"])
        high_chol = st.selectbox("Kolesterol Tinggi?", ["Tidak", "Ya"])
        berat_badan = st.number_input("Berat Badan (kg)", min_value=30.0, max_value=200.0, value=65.0)
        tinggi_badan = st.number_input("Tinggi Badan (cm)", min_value=100.0, max_value=250.0, value=165.0)
        
        # Kalkulasi BMI Otomatis
        bmi = berat_badan / ((tinggi_badan / 100) ** 2)
        
        st.info(f"📊 Indeks Massa Tubuh (BMI) Anda terhitung: **{bmi:.2f}**")
        stroke = st.selectbox("Riwayat Stroke?", ["Tidak", "Ya"])
        heart_disease = st.selectbox("Riwayat Penyakit Jantung?", ["Tidak", "Ya"])

    with col2:
        st.subheader("Gaya Hidup & Perilaku")
        smoker = st.selectbox("Perokok Aktif?", ["Tidak", "Ya"])
        phys_activity = st.selectbox("Rutin Olahraga (30 hari terakhir)?", ["Ya", "Tidak"])
        veggies = st.selectbox("Rutin Makan Sayur Setiap Hari?", ["Ya", "Tidak"])

    st.markdown("---")

    # Tombol Prediksi
    if st.button("🔍 Analisis Risiko Sekarang", type="primary", use_container_width=True):
        # Konversi Teks ke Angka
        val_bp = 1.0 if high_bp == "Ya" else 0.0
        val_chol = 1.0 if high_chol == "Ya" else 0.0
        val_stroke = 1.0 if stroke == "Ya" else 0.0
        val_heart = 1.0 if heart_disease == "Ya" else 0.0
        val_smoker = 1.0 if smoker == "Ya" else 0.0
        val_phys = 1.0 if phys_activity == "Ya" else 0.0
        val_veggies = 1.0 if veggies == "Ya" else 0.0
        
        # Susunan Array Fitur Mentah
        fitur_mentah = np.array([[
            val_bp, val_chol, 1.0, bmi, val_smoker, val_stroke, 
            val_heart, val_phys, 1.0, val_veggies, 0.0, 1.0, 
            0.0, 3.0, 0.0, 0.0, 0.0, 1.0, 9.0, 5.0, 8.0
        ]])
        
        # Scaling fitur
        fitur_scaled = scaler.transform(fitur_mentah)
        
        # Prediksi Probabilitas
        probabilitas = model.predict_proba(fitur_scaled)[0][1] * 100
        
        # Menampilkan Hasil
        st.subheader("Hasil Analisis Risiko:")
        st.write(f"Tingkat Probabilitas Risiko: **{probabilitas:.2f}%**")
        st.progress(int(probabilitas))
        
        # Logika Kategori Risiko
        if probabilitas >= 70.0:
            st.error("🚨 **Kategori: RISIKO TINGGI DIABETES**")
            st.write("Sistem mendeteksi banyak faktor risiko pada kondisi Anda.")
            st.info("Saran Medis: Segera jadwalkan pemeriksaan gula darah dan konsultasi dengan dokter.")
        
        elif probabilitas >= 40.0:
            st.warning("⚠️ **Kategori: RISIKO SEDANG (Waspada)**")
            st.write("Sistem mendeteksi awal mula faktor risiko yang perlu diperhatikan.")
            st.info("Saran Medis: Mulai kurangi konsumsi gula, jaga berat badan ideal, dan rutinkan olahraga.")
        
        else:
            st.success("✅ **Kategori: NORMAL / RISIKO RENDAH**")
            st.write("Kondisi klinis dan gaya hidup Anda saat ini tergolong aman.")
            st.info("Saran Medis: Pertahankan pola makan bergizi dan gaya hidup aktif Anda!")