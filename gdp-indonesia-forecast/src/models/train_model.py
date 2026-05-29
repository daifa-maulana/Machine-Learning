import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error


# Kolom fitur yang digunakan untuk training
FEATURE_COLS = ['year_int', 'lag_1', 'lag_2', 'lag_3', 'rolling_mean_3']


def train_and_forecast(df, periods=5, n_estimators=200, random_state=42):
    """
    Melatih model Random Forest untuk time series forecasting
    dan memprediksi GDP Growth secara iteratif ke masa depan.
    
    Pendekatan Iteratif:
    - Prediksi tahun N+1 dibuat dari data tahun N.
    - Hasil prediksi N+1 digunakan sebagai lag input untuk prediksi N+2, dst.
    
    Args:
        df (pd.DataFrame): DataFrame hasil preprocessing dengan lag features.
        periods (int): Jumlah tahun ke depan yang ingin diprediksi.
        n_estimators (int): Jumlah pohon dalam Random Forest.
        random_state (int): Random seed untuk reproducibility.
        
    Returns:
        tuple: (model, forecast_df, metrics)
            - model: Model RandomForestRegressor yang sudah dilatih.
            - forecast_df: DataFrame prediksi (ds, yhat, yhat_lower, yhat_upper).
            - metrics: Dict berisi MAE, RMSE, dan MAPE.
    """
    # --- TRAINING ---
    X = df[FEATURE_COLS]
    y = df['y']

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        max_features='sqrt',       # Teknik regularisasi standar RF
        min_samples_leaf=2         # Hindari overfitting pada data kecil
    )
    model.fit(X, y)

    # --- EVALUASI pada data historis ---
    y_pred_hist = model.predict(X)
    mae = mean_absolute_error(y, y_pred_hist)
    rmse = np.sqrt(mean_squared_error(y, y_pred_hist))
    mape = mean_absolute_percentage_error(y, y_pred_hist)
    metrics = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}

    # --- FORECASTING ITERATIF ---
    # Simpan semua nilai y (historis) untuk menghitung lag
    history_values = list(df['y'].values)
    last_year = df['year_int'].max()

    forecast_rows = []

    for i in range(1, periods + 1):
        next_year = last_year + i

        # Hitung lag dari history yang terus bertumbuh
        lag_1 = history_values[-1]
        lag_2 = history_values[-2]
        lag_3 = history_values[-3]
        rolling_mean_3 = np.mean(history_values[-3:])

        X_future = pd.DataFrame([[next_year, lag_1, lag_2, lag_3, rolling_mean_3]],
                                 columns=FEATURE_COLS)

        # Prediksi titik tengah
        yhat = model.predict(X_future)[0]

        # Simulasi uncertainty interval menggunakan std prediksi dari tiap pohon
        tree_preds = np.array([tree.predict(X_future)[0] for tree in model.estimators_])
        std_pred = np.std(tree_preds)
        yhat_lower = yhat - 1.96 * std_pred
        yhat_upper = yhat + 1.96 * std_pred

        forecast_rows.append({
            'ds': pd.Timestamp(f'{next_year}-01-01'),
            'year_int': next_year,
            'yhat': yhat,
            'yhat_lower': yhat_lower,
            'yhat_upper': yhat_upper
        })

        # Update history untuk iterasi berikutnya
        history_values.append(yhat)

    forecast_df = pd.DataFrame(forecast_rows)

    return model, forecast_df, metrics
