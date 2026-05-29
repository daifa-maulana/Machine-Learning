import pandas as pd
import plotly.graph_objs as go


def plot_interactive_forecast(df_processed, forecast_df):
    """
    Membuat grafik interaktif Plotly yang memisahkan Data Historis
    dengan Proyeksi Masa Depan (Random Forest) secara visual yang nyambung.
    
    Args:
        df_processed (pd.DataFrame): DataFrame historis hasil preprocessing (kolom 'ds' dan 'y').
        forecast_df (pd.DataFrame): DataFrame prediksi masa depan dari model Random Forest.
        
    Returns:
        plotly.graph_objs.Figure
    """
    hist = df_processed.copy()
    hist['Tahun'] = hist['ds'].dt.year

    fut = forecast_df.copy()
    fut['Tahun'] = fut['ds'].dt.year

    # Titik penyambung agar garis prediksi menyambung sempurna dari ujung historis
    last_year = int(hist['Tahun'].iloc[-1])
    last_val  = float(hist['y'].iloc[-1])

    connect = pd.DataFrame({
        'Tahun':      [last_year],
        'yhat':       [last_val],
        'yhat_lower': [last_val],
        'yhat_upper': [last_val],
    })
    plot_future = pd.concat(
        [connect, fut[['Tahun', 'yhat', 'yhat_lower', 'yhat_upper']]],
        ignore_index=True
    )

    fig = go.Figure()

    # --- Trace 1: Area Confidence Interval (hanya masa depan) ---
    fig.add_trace(go.Scatter(
        x=plot_future['Tahun'].tolist() + plot_future['Tahun'].tolist()[::-1],
        y=plot_future['yhat_upper'].tolist() + plot_future['yhat_lower'].tolist()[::-1],
        fill='toself',
        fillcolor='rgba(59, 130, 246, 0.15)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=True,
        name='Rentang Toleransi Error'
    ))

    # --- Trace 2: Garis Prediksi Masa Depan ---
    fig.add_trace(go.Scatter(
        x=plot_future['Tahun'],
        y=plot_future['yhat'],
        mode='lines',
        line=dict(color='#3B82F6', width=3),
        name='Proyeksi Masa Depan (Random Forest)',
        hovertemplate='Tahun: %{x} | Proyeksi GDP: %{y:.2f}%'
    ))

    # --- Trace 3: Data Historis Asli ---
    fig.add_trace(go.Scatter(
        x=hist['Tahun'],
        y=hist['y'],
        mode='lines+markers',
        line=dict(color='#1F2937', width=1.5),
        marker=dict(
            color='#F59E0B', size=7, symbol='circle',
            line=dict(color='white', width=1)
        ),
        name='Data Historis (Realita)',
        hovertemplate='Tahun: %{x} | Realisasi GDP: %{y:.2f}%'
    ))

    fig.update_layout(
        title=dict(
            text='Lintasan Pertumbuhan Ekonomi Indonesia | Data Historis vs Proyeksi Random Forest',
            y=0.93, x=0.05,
            xanchor='left', yanchor='top',
            font=dict(size=20, color='#111827', family='Arial, sans-serif')
        ),
        xaxis=dict(
            title='Tahun',
            tickmode='linear', dtick=5,
            showgrid=False, zeroline=False,
            title_font=dict(size=14, color='#4B5563'),
            tickfont=dict(color='#6B7280')
        ),
        yaxis=dict(
            title='Pertumbuhan GDP (%)',
            showgrid=True, gridcolor='#F3F4F6',
            zeroline=True, zerolinecolor='#9CA3AF', zerolinewidth=2,
            title_font=dict(size=14, color='#4B5563'),
            tickfont=dict(color='#6B7280')
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        hovermode='x unified',
        legend=dict(
            orientation='h', yanchor='bottom', y=1.05, xanchor='right', x=1,
            bgcolor='rgba(255,255,255,0.8)', bordercolor='#E5E7EB', borderwidth=1,
            font=dict(size=12)
        ),
        margin=dict(l=60, r=40, t=110, b=60)
    )

    # Anotasi konteks sejarah
    fig.add_annotation(
        x=1998, y=-13.1, text="Krisis Asia '98",
        showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor='#9CA3AF',
        ax=0, ay=-45, font=dict(color='#EF4444', size=11)
    )
    fig.add_annotation(
        x=2020, y=-2.06, text='Pandemi COVID-19',
        showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor='#9CA3AF',
        ax=0, ay=-45, font=dict(color='#EF4444', size=11)
    )

    return fig


def plot_feature_importance(model, feature_names):
    """
    Membuat bar chart horizontal Feature Importance yang diperjelas:
    - Label persentase di ujung setiap bar
    - Warna gradasi dari terang (kecil) ke gelap (besar)
    - Anotasi untuk fitur paling berpengaruh

    Args:
        model: Model RandomForestRegressor yang sudah dilatih.
        feature_names (list): Nama-nama fitur input yang digunakan.

    Returns:
        plotly.graph_objs.Figure
    """
    importances = model.feature_importances_
    sorted_idx  = importances.argsort()   # urutkan dari kecil ke besar

    label_map = {
        'year_int':       '📅 Tahun (Tren Jangka Panjang)',
        'lag_1':          '📌 GDP Tahun Lalu (Lag-1)',
        'lag_2':          '📌 GDP 2 Tahun Lalu (Lag-2)',
        'lag_3':          '📌 GDP 3 Tahun Lalu (Lag-3)',
        'rolling_mean_3': '📊 Rata-rata GDP 3 Tahun Terakhir',
    }
    labels  = [label_map.get(feature_names[i], feature_names[i]) for i in sorted_idx]
    values  = importances[sorted_idx]
    pct_txt = [f'{v*100:.1f}%' for v in values]   # teks persentase di ujung bar

    # Warna: fitur terkecil = biru muda, terbesar = biru tua
    colors  = [
        f'rgba(59, 130, 246, {0.25 + 0.75 * (v / values.max()):.2f})'
        for v in values
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=values,
        y=labels,
        orientation='h',
        marker=dict(color=colors, line=dict(color='white', width=1)),
        text=pct_txt,          # tampilkan persentase langsung di dalam/ujung bar
        textposition='outside',
        textfont=dict(size=13, color='#1F2937', family='Arial, sans-serif'),
        hovertemplate=(
            '<b>%{y}</b><br>'
            'Skor Importansi : <b>%{x:.4f}</b><br>'
            'Kontribusi       : <b>%{text}</b><extra></extra>'
        )
    ))

    # Garis vertikal penanda rata-rata
    avg_importance = float(values.mean())
    fig.add_vline(
        x=avg_importance,
        line=dict(color='#EF4444', width=1.5, dash='dot'),
        annotation_text=f'Rata-rata: {avg_importance*100:.1f}%',
        annotation_position='top right',
        annotation_font=dict(color='#EF4444', size=11)
    )

    fig.update_layout(
        title=dict(
            text=(
                '<b>Seberapa Besar Pengaruh Tiap Fitur terhadap Prediksi?</b><br>'
                '<sup>Semakin panjang & gelap batangnya → semakin besar kontribusinya dalam membentuk prediksi GDP</sup>'
            ),
            x=0.0, xanchor='left',
            font=dict(size=16, color='#111827', family='Arial, sans-serif')
        ),
        xaxis=dict(
            title='Skor Importansi (0 = tidak berpengaruh, 1 = paling berpengaruh)',
            title_font=dict(size=12, color='#4B5563'),
            tickformat='.2f',
            showgrid=True, gridcolor='#F3F4F6',
            range=[0, values.max() * 1.25]   # beri ruang untuk label teks
        ),
        yaxis=dict(
            title='',
            tickfont=dict(size=12, color='#1F2937')
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=240, r=80, t=100, b=50),
        height=360
    )
    return fig
