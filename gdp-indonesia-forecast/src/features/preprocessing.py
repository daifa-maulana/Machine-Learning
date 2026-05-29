import pandas as pd
import numpy as np


def preprocess_data(df, indicator_col):
    """
    Melakukan preprocessing data raw untuk format Random Forest.
    
    Proses meliputi:
    1. Handle missing value (forward fill dan backward fill)
    2. Konversi kolom tahun menjadi datetime dan integer
    3. Membuat lag features untuk keperluan model ML
    
    Args:
        df (pd.DataFrame): DataFrame mentah dari World Bank.
        indicator_col (str): Nama kolom yang berisi nilai target.
        
    Returns:
        pd.DataFrame: DataFrame bersih dengan kolom 'ds', 'y', dan lag features.
    """
    df_clean = df.copy()

    # 1. Handle missing value
    if df_clean[indicator_col].isnull().any():
        df_clean[indicator_col] = df_clean[indicator_col].ffill().bfill()

    # 2. Format kolom tahun & target
    df_clean['ds'] = pd.to_datetime(df_clean['year'], format='%Y')
    df_clean['year_int'] = df_clean['year'].astype(int)
    df_clean.rename(columns={indicator_col: 'y'}, inplace=True)

    # Urutkan ascending
    df_clean = df_clean[['ds', 'year_int', 'y']].sort_values('ds').reset_index(drop=True)

    # 3. Buat lag features (nilai GDP 1, 2, dan 3 tahun sebelumnya)
    df_clean['lag_1'] = df_clean['y'].shift(1)   # GDP tahun sebelumnya
    df_clean['lag_2'] = df_clean['y'].shift(2)   # GDP 2 tahun sebelumnya
    df_clean['lag_3'] = df_clean['y'].shift(3)   # GDP 3 tahun sebelumnya

    # 4. Rolling mean 3 tahun sebagai feature tambahan
    df_clean['rolling_mean_3'] = df_clean['y'].shift(1).rolling(window=3).mean()

    # Hapus baris yang memiliki NaN akibat lag (baris awal tidak punya nilai lag)
    df_clean = df_clean.dropna().reset_index(drop=True)

    return df_clean
