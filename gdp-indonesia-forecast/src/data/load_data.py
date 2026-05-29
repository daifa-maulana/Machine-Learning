import os
import pandas as pd
import wbdata

def download_wdi_data(indicator, country, start_year, end_year, output_path):
    """
    Download data dari World Bank (WDI) dan menyimpannya ke format CSV.
    
    Args:
        indicator (str): Kode WDI Indicator (contoh: 'NY.GDP.MKTP.KD.ZG').
        country (str): Kode negara (contoh: 'ID' untuk Indonesia).
        start_year (int): Tahun mulai.
        end_year (int): Tahun akhir.
        output_path (str): Path tujuan untuk menyimpan file CSV.
        
    Returns:
        pd.DataFrame: DataFrame yang berhasil diunduh, atau None jika gagal.
    """
    print(f"Mengunduh data untuk indikator {indicator} negara {country}...")
    try:
        # Konversi indikator ke dictionary sesuai format wbdata
        indicators = {indicator: 'value'}
        
        # Unduh data menggunakan wbdata
        df = wbdata.get_dataframe(indicators, country=country)
        
        # Reset index agar 'date' menjadi kolom
        df = df.reset_index()
        
        # Filter tahun sesuai range start_year dan end_year
        df['date'] = df['date'].astype(int)
        df = df[(df['date'] >= start_year) & (df['date'] <= end_year)].copy()
        
        # Ubah nama kolom agar sesuai dengan format lama pandas_datareader
        df.rename(columns={'date': 'year', 'value': indicator}, inplace=True)
        df['country'] = country
        
        # Urutkan berdasarkan tahun (ascending)
        df = df.sort_values('year').reset_index(drop=True)
        
        # Buat direktori jika belum ada
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Menyimpan DataFrame ke file CSV
        df.to_csv(output_path, index=False)
        print(f"Data berhasil disimpan ke {output_path}")
        return df
    
    except Exception as e:
        print(f"Terjadi kesalahan saat mengunduh data: {e}")
        return None

if __name__ == "__main__":
    # Test fungsi secara manual
    download_wdi_data(
        indicator='NY.GDP.MKTP.KD.ZG', 
        country='ID', 
        start_year=1990, 
        end_year=2024, 
        output_path=os.path.join("data", "raw", "gdp_indonesia.csv")
    )
