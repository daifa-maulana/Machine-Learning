import streamlit as st
import os
import pandas as pd
import datetime
import warnings

warnings.filterwarnings('ignore')

from src.data.load_data import download_wdi_data
from src.features.preprocessing import preprocess_data
from src.models.train_model import train_and_forecast, FEATURE_COLS
from src.visualization.plot import plot_interactive_forecast, plot_feature_importance

# --- PAGE CONFIG ---
st.set_page_config(page_title="prediksiekonomi.id", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    .main-title { font-size:2.8rem; color:#1E3A8A; font-weight:800; text-align:center; margin-bottom:0px; }
    .sub-title  { font-size:1.1rem; color:#4B5563; text-align:center; margin-top:5px; margin-bottom:30px; }
    .metric-box { background:#F8FAFC; padding:20px; border-radius:12px; border-left:6px solid #3B82F6;
                  box-shadow: 0 4px 6px -1px rgba(0,0,0,.1); }
    .metric-label { font-size:1rem; font-weight:600; color:#64748B; margin-bottom:5px; }
    .metric-value { font-size:2rem; font-weight:700; color:#0F172A; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">📈 prediksiekonomi.id</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Platform Prediksi Pertumbuhan Ekonomi Indonesia &nbsp;|&nbsp; Powered by <b>Random Forest</b> Machine Learning</p>', unsafe_allow_html=True)

# --- CONSTANTS ---
INDICATOR   = 'NY.GDP.MKTP.KD.ZG'
COUNTRY     = 'ID'
START_YEAR  = 1990
END_YEAR    = 2024
DATA_DIR    = os.path.join(os.getcwd(), "data", "raw")
DATA_PATH   = os.path.join(DATA_DIR, "gdp_indonesia.csv")

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/9/9f/Flag_of_Indonesia.svg", width=120)
    st.title("⚙️ Panel Kontrol Model")

    periods = st.slider("🗓️ Tahun Prediksi ke Depan:", min_value=1, max_value=15, value=5)

    st.markdown("---")
    st.markdown("### 🌲 Jumlah Pohon (n_estimators)")
    n_trees = st.slider("Jumlah Pohon:", min_value=50, max_value=500, step=50, value=200)

    # Penjelasan n_estimators
    if n_trees <= 100:
        level_text = "⚡ **Cepat** — cocok untuk eksplorasi awal."
        level_color = "#FEF3C7"
    elif n_trees <= 250:
        level_text = "⚖️ **Seimbang** — akurasi & kecepatan optimal."
        level_color = "#D1FAE5"
    else:
        level_text = "🎯 **Presisi Tinggi** — lebih lambat tapi lebih stabil."
        level_color = "#DBEAFE"

    st.markdown(
        f"""
        <div style='background:{level_color}; padding:10px 14px; border-radius:8px; font-size:0.9rem; color:#1F2937;'>
        {level_text}<br><br>
        <b>Apa itu n_estimators?</b><br>
        Ibarat mengumpulkan pendapat dari banyak ahli sebelum memutuskan sesuatu.
        Model Random Forest membangun <b>{n_trees} pohon keputusan</b> yang berbeda,
        lalu menggabungkan semua hasilnya menjadi satu prediksi akhir yang lebih akurat dan stabil.
        <br><br>
        🔼 Angka lebih besar → prediksi lebih stabil, tapi waktu komputasi lebih lama.<br>
        🔽 Angka lebih kecil → prediksi lebih cepat, tapi bisa lebih mudah meleset.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.info(
        "📖 **Tentang Model**\n\n"
        "**Random Forest** = Gabungan banyak *decision tree*. "
        "Setiap pohon belajar dari data yang sedikit berbeda, "
        "sehingga hasil gabungannya lebih tahan terhadap data ekstrem (krisis, pandemi)."
    )
    st.caption(f"Tahun Historis Terakhir: {END_YEAR}")


# --- PIPELINE ---
with st.spinner("⏳ Memuat data & melatih model Random Forest..."):
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(DATA_PATH):
        raw_df = pd.read_csv(DATA_PATH)
    else:
        raw_df = download_wdi_data(INDICATOR, COUNTRY, START_YEAR, END_YEAR, DATA_PATH)

if raw_df is None:
    st.error("Gagal memuat data. Periksa koneksi internet Anda.")
    st.stop()

df_processed = preprocess_data(raw_df, INDICATOR)
model, forecast_df, metrics = train_and_forecast(df_processed, periods=periods, n_estimators=n_trees)

# --- TABS ---
tab1, tab2, tab3 = st.tabs(["📊 Visualisasi & Prediksi", "📋 Data & Evaluasi Model", "📖 Penjelasan Metrik"])

with tab1:
    st.subheader("Tren Historis & Proyeksi Interaktif")
    st.write(
        f"Grafik di bawah memadukan **data nyata** sejak **{START_YEAR}** dengan **proyeksi Random Forest** "
        f"untuk **{periods} tahun ke depan ({END_YEAR + 1}–{END_YEAR + periods})**. "
        "Garis oranye/hitam = realita. Garis biru = prediksi."
    )

    fig_forecast = plot_interactive_forecast(df_processed, forecast_df)
    st.plotly_chart(fig_forecast, width="stretch")

    st.info(
        "💡 **Tips:** Hover kursor ke grafik untuk melihat nilai persis tiap tahun. "
        "Area biru muda = Rentang toleransi error prediksi (Confidence Interval 95%)."
    )

    with st.expander("🌲 Klik untuk melihat Tingkat Pengaruh Fitur (Feature Importance)"):
        st.write(
            "Fitur manakah yang paling berpengaruh dalam membentuk prediksi model ini? "
            "Grafik ini menunjukkan seberapa besar kontribusi setiap variabel input."
        )
        fig_imp = plot_feature_importance(model, FEATURE_COLS)
        st.plotly_chart(fig_imp, width="stretch")

with tab2:
    st.subheader("Seberapa Akurat Model Ini?")
    st.write("Dievaluasi terhadap data historis. **Semakin kecil nilainya, semakin presisi modelnya.**")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'''<div class="metric-box" style="border-left-color:#3B82F6;">
            <div class="metric-label">MAE — Error Rata-rata</div>
            <div class="metric-value">{metrics["MAE"]:.3f}%</div></div>''', unsafe_allow_html=True)
    with col2:
        st.markdown(f'''<div class="metric-box" style="border-left-color:#EF4444;">
            <div class="metric-label">RMSE — Error Sensitif</div>
            <div class="metric-value">{metrics["RMSE"]:.3f}%</div></div>''', unsafe_allow_html=True)
    with col3:
        st.markdown(f'''<div class="metric-box" style="border-left-color:#10B981;">
            <div class="metric-label">MAPE — Error Persentase</div>
            <div class="metric-value">{metrics["MAPE"]:.2%}</div></div>''', unsafe_allow_html=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)
    colA, colB = st.columns(2)

    with colA:
        st.subheader("🔮 Tabel Proyeksi Masa Depan")
        tbl = forecast_df[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        tbl.rename(columns={'ds': 'Tahun', 'yhat': 'Proyeksi GDP (%)',
                            'yhat_lower': 'Batas Bawah', 'yhat_upper': 'Batas Atas'}, inplace=True)
        tbl['Tahun'] = tbl['Tahun'].dt.year
        tbl[['Proyeksi GDP (%)', 'Batas Bawah', 'Batas Atas']] = \
            tbl[['Proyeksi GDP (%)', 'Batas Bawah', 'Batas Atas']].round(2)
        st.dataframe(tbl, width="stretch", hide_index=True)

    with colB:
        st.subheader("📂 Data Asli World Bank")
        st.write(f"Indikator: `{INDICATOR}` | Negara: Indonesia (`{COUNTRY}`)")
        display_raw = raw_df[['year', INDICATOR]].rename(
            columns={'year': 'Tahun', INDICATOR: 'GDP Growth (%)'})
        display_raw['GDP Growth (%)'] = display_raw['GDP Growth (%)'].round(3)
        st.dataframe(display_raw, width="stretch", hide_index=True)

with tab3:
    st.subheader("Kamus Istilah & Cara Kerja Model")
    st.markdown("""
    ### 🌲 Mengapa Random Forest untuk Forecasting?

    **Random Forest** adalah algoritma *ensemble* yang membangun ratusan pohon keputusan (*decision trees*)
    secara bersamaan, lalu menggabungkan hasilnya menjadi satu prediksi yang lebih stabil dan akurat.
    Cocok untuk data GDP karena mampu menangkap pola non-linear yang kompleks.

    ### 🔧 Fitur Input yang Digunakan
    | Fitur | Penjelasan |
    |---|---|
    | `Tahun` | Tren jangka panjang berbasis tahun |
    | `Lag-1` | Nilai GDP tahun sebelumnya |
    | `Lag-2` | Nilai GDP 2 tahun sebelumnya |
    | `Lag-3` | Nilai GDP 3 tahun sebelumnya |
    | `Rolling Mean 3 Tahun` | Rata-rata GDP 3 tahun terakhir sebagai indikator tren jangka menengah |

    ### 📐 Metrik Evaluasi
    - **MAE (Mean Absolute Error):** Rata-rata selisih mutlak antara prediksi dan nilai asli. Jika MAE = 1.2, berarti model meleset rata-rata 1.2% dari kenyataan.
    - **RMSE (Root Mean Squared Error):** Sensitif terhadap error besar. Jika model sangat meleset di satu tahun (misal: Pandemi 2020), RMSE akan lebih tinggi dari MAE.
    - **MAPE (Mean Absolute Percentage Error):** Persentase melesetnya prediksi. MAPE 5% = prediksi meleset 5% dari nilai asli.
    """)
