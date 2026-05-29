# GDP Indonesia Forecast

Aplikasi ini adalah sistem *end-to-end* Time Series Forecasting untuk memprediksi Pertumbuhan Ekonomi (GDP Growth %) Indonesia menggunakan model **Prophet**. Sesuai permintaan, aplikasi ini telah dideploy dan dapat dijalankan secara interaktif menggunakan **Streamlit**.

## Struktur Proyek
```text
gdp-indonesia-forecast/
├── data/
│   └── raw/
│       └── gdp_indonesia.csv   # Data historis dari World Bank (Diunduh otomatis)
├── notebooks/
│   ├── 01_eda_gdp.ipynb        # Exploratory Data Analysis
│   └── 02_modeling_gdp.ipynb   # Eksperimen modeling
├── src/
│   ├── data/
│   │   └── load_data.py        # Modul download data
│   ├── features/
│   │   └── preprocessing.py    # Modul preprocessing
│   ├── models/
│   │   └── train_model.py      # Modul training & evaluasi
│   └── visualization/
│       └── plot.py             # Modul visualisasi
├── app.py                      # Streamlit application entry point
├── requirements.txt            # Dependencies
└── README.md                   # Dokumentasi
```

## Cara Instalasi
1. Pastikan Anda memiliki Python versi 3.8 ke atas.
2. Buka terminal/command prompt di dalam folder proyek `gdp-indonesia-forecast`.
3. Install semua library yang dibutuhkan dengan menjalankan:
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan
Aplikasi ini berjalan sebagai aplikasi web interaktif melalui Streamlit.

1. Di terminal Anda, jalankan perintah berikut:
   ```bash
   streamlit run app.py
   ```
2. Browser Anda akan terbuka secara otomatis pada `http://localhost:8501`.

Aplikasi akan memuat/mendownload data otomatis dari World Bank (indikator `NY.GDP.MKTP.KD.ZG`), membersihkan *missing values*, melatih model **Prophet**, membuat prediksi (default 5 tahun, 2025-2029), menghitung metrik evaluasi (MAE, RMSE, MAPE), dan memvisualisasikan hasilnya.
