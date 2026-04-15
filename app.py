"""
app.py  –  Gold Price Prediction Dashboard
Streamlit UI (Task 5.1)

Chạy: streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
import shap
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime, timedelta

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Gold Price Predictor",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background: #0a0e1a;
    color: #e0e6f0;
}

/* Gradient header */
.main-header {
    background: linear-gradient(135deg, #1a1f35 0%, #0d1117 50%, #1a2a1a 100%);
    border: 1px solid #2a3050;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 28px;
    text-align: center;
}
.main-header h1 {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #ffd700, #ffaa00, #ff8c00);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 8px 0;
}
.main-header p {
    color: #8a9bb8;
    font-size: 1.05rem;
    margin: 0;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #151c30 0%, #1a2235 100%);
    border: 1px solid #2a3555;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    margin-bottom: 12px;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.4);
}
.metric-label {
    font-size: 0.78rem;
    color: #6b7a99;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #ffd700;
}
.metric-subtext {
    font-size: 0.82rem;
    color: #8a9bb8;
    margin-top: 4px;
}

/* Prediction badge */
.pred-up {
    background: linear-gradient(135deg, #00c9a7, #00a388);
    color: white;
    padding: 16px 32px;
    border-radius: 12px;
    font-size: 1.6rem;
    font-weight: 700;
    text-align: center;
    letter-spacing: 1px;
}
.pred-down {
    background: linear-gradient(135deg, #f6737a, #d94f57);
    color: white;
    padding: 16px 32px;
    border-radius: 12px;
    font-size: 1.6rem;
    font-weight: 700;
    text-align: center;
    letter-spacing: 1px;
}

/* Section header */
.section-header {
    font-size: 1.2rem;
    font-weight: 600;
    color: #c8d4e8;
    border-left: 4px solid #ffd700;
    padding-left: 12px;
    margin: 24px 0 16px 0;
}

/* Stremlit overrides */
.stSelectbox label, .stSlider label, .stDateInput label {
    color: #8a9bb8 !important;
    font-size: 0.85rem !important;
}
[data-testid="stMetricValue"] { color: #ffd700; }
.stTabs [data-baseweb="tab"] {
    color: #8a9bb8;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    color: #ffd700 !important;
    border-bottom: 2px solid #ffd700;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Paths
# ─────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent
DATA_PROC  = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────
# Helper: Load data & models (cached)
# ─────────────────────────────────────────
@st.cache_data(show_spinner="📡 Đang tải dữ liệu...")
def load_data():
    """Load processed feature data."""
    path = DATA_PROC / "gold_features.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


@st.cache_resource(show_spinner="🤖 Đang tải mô hình...")
def load_model(name: str):
    """Load a saved model from disk."""
    path = MODELS_DIR / f"{name}.joblib"
    if path.exists():
        return joblib.load(path)
    return None


FEATURE_COLS = [
    "Returns_1d", "Returns_5d", "Returns_20d",
    "High_Low_Pct", "Price_DXY_Ratio",
    "RSI_14", "ROC_5",
    "MACD", "MACD_Signal", "MACD_Hist",
    "EMA_20_50_Cross", "EMA_50_200_Cross",
    "BB_Pct", "BB_Band", "ATR_14",
    "OBV", "DXY_Close", "FED_Rate",
]


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Cài đặt")
    st.markdown("---")

    model_choice = st.selectbox(
        "🤖 Chọn mô hình dự đoán",
        options=["random_forest", "svm_rbf", "svm_linear",
                 "svm_optimised", "rf_optimised", "baseline_lr"],
        format_func=lambda x: {
            "random_forest":  "🌲 Random Forest",
            "svm_rbf":        "⚡ SVM (RBF kernel)",
            "svm_linear":     "📐 SVM (Linear kernel)",
            "svm_optimised":  "🔧 SVM (Optimised)",
            "rf_optimised":   "🔧 RF (Optimised)",
            "baseline_lr":    "📊 Baseline (LR)",
        }.get(x, x),
        key="model_select",
    )

    st.markdown("---")
    lookback_days = st.slider(
        "📅 Hiển thị N ngày gần nhất",
        min_value=60, max_value=1000, value=252, step=30,
        key="lookback",
    )
    st.markdown("---")

    initial_capital = st.number_input(
        "💰 Vốn ban đầu (€)",
        min_value=1000.0, max_value=1_000_000.0,
        value=8475.08, step=100.0, format="%.2f",
        key="capital",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#5a6a85; line-height:1.6'>
    📌 <b>Ghi chú:</b><br>
    • Dữ liệu: yfinance (GC=F, DXY, ^TNX)<br>
    • Mô hình: SVM & Random Forest<br>
    • Chỉ báo: RSI, MACD, BB, EMA<br>
    • Dự đoán: Tăng/Giảm ngày tiếp theo
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# Header
# ─────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🥇 Gold Price Predictor</h1>
    <p>Dự đoán biến động giá vàng sử dụng SVM & Random Forest | Data: Yahoo Finance</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Load data
# ─────────────────────────────────────────
df = load_data()

if df is None:
    st.error("""
    ⚠️ **Chưa có dữ liệu!**
    
    Hãy chạy pipeline thu thập dữ liệu trước:
    ```bash
    python -c "from src.data_pipeline import run_data_pipeline; run_data_pipeline()"
    python -c "from src.feature_engineering import run_feature_pipeline; run_feature_pipeline()"
    ```
    """)
    st.stop()

df_display = df.tail(lookback_days).copy()

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Biểu đồ Giá",
    "🤖 Dự đoán",
    "📈 Backtesting",
    "🔍 XAI / SHAP",
])


# ═══════════════════════════════════════════
# TAB 1: PRICE CHART
# ═══════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Biểu đồ nến giá vàng (GC=F)</div>',
                unsafe_allow_html=True)

    # KPI row
    last_close  = float(df["Close"].iloc[-1])
    prev_close  = float(df["Close"].iloc[-2])
    change      = last_close - prev_close
    pct_change  = change / prev_close * 100
    last_dxy    = float(df["DXY_Close"].iloc[-1])
    last_rsi    = float(df["RSI_14"].iloc[-1]) if "RSI_14" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Giá vàng hiện tại (USD/oz)", f"${last_close:,.2f}",
                  f"{change:+.2f} ({pct_change:+.2f}%)")
    with c2:
        st.metric("Chỉ số DXY", f"{last_dxy:.2f}")
    with c3:
        rsi_color = "🔴" if last_rsi > 70 else ("🟢" if last_rsi < 30 else "🟡")
        st.metric(f"RSI(14) {rsi_color}", f"{last_rsi:.1f}")
    with c4:
        macd_val = float(df["MACD"].iloc[-1]) if "MACD" in df.columns else 0
        st.metric("MACD", f"{macd_val:.2f}")

    # Candlestick
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.50, 0.15, 0.20, 0.15],
        subplot_titles=("Giá Vàng (OHLC)", "Volume", "RSI(14)", "MACD"),
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df_display.index,
        open=df_display["Open"],
        high=df_display["High"],
        low=df_display["Low"],
        close=df_display["Close"],
        name="GC=F",
        increasing_line_color="#00c9a7",
        decreasing_line_color="#f6737a",
        increasing_fillcolor="#00c9a7",
        decreasing_fillcolor="#f6737a",
    ), row=1, col=1)

    # EMA overlays
    for ema_col, color, label in [
        ("EMA_20", "#ffd700", "EMA20"),
        ("EMA_50", "#ff8c00", "EMA50"),
        ("EMA_200","#ff4500", "EMA200"),
    ]:
        if ema_col in df_display.columns:
            fig.add_trace(go.Scatter(
                x=df_display.index, y=df_display[ema_col],
                name=label, line=dict(color=color, width=1.2),
                opacity=0.85,
            ), row=1, col=1)

    # BB
    if "BB_Upper" in df_display.columns:
        fig.add_trace(go.Scatter(
            x=df_display.index, y=df_display["BB_Upper"],
            name="BB Upper", line=dict(color="#7b68ee", width=1, dash="dot"),
            opacity=0.6,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df_display.index, y=df_display["BB_Lower"],
            name="BB Lower", line=dict(color="#7b68ee", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(123,104,238,0.05)",
            opacity=0.6,
        ), row=1, col=1)

    # Volume
    colors_vol = ["#f6737a" if c < o else "#00c9a7"
                  for c, o in zip(df_display["Close"], df_display["Open"])]
    fig.add_trace(go.Bar(
        x=df_display.index, y=df_display["Volume"],
        name="Volume", marker_color=colors_vol, opacity=0.7,
    ), row=2, col=1)

    # RSI
    if "RSI_14" in df_display.columns:
        fig.add_trace(go.Scatter(
            x=df_display.index, y=df_display["RSI_14"],
            name="RSI(14)", line=dict(color="#9b59b6", width=1.5),
        ), row=3, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="red",   row=3, col=1, opacity=0.5)
        fig.add_hline(y=30, line_dash="dot", line_color="green", row=3, col=1, opacity=0.5)

    # MACD
    if "MACD" in df_display.columns:
        fig.add_trace(go.Scatter(
            x=df_display.index, y=df_display["MACD"],
            name="MACD", line=dict(color="#3498db", width=1.5),
        ), row=4, col=1)
        fig.add_trace(go.Scatter(
            x=df_display.index, y=df_display["MACD_Signal"],
            name="Signal", line=dict(color="#e67e22", width=1.5),
        ), row=4, col=1)
        macd_hist = df_display["MACD_Hist"]
        hist_colors = ["#00c9a7" if v >= 0 else "#f6737a" for v in macd_hist]
        fig.add_trace(go.Bar(
            x=df_display.index, y=macd_hist,
            name="Histogram", marker_color=hist_colors, opacity=0.6,
        ), row=4, col=1)

    fig.update_layout(
        height=780,
        paper_bgcolor="#0a0e1a",
        plot_bgcolor="#0d1117",
        font=dict(color="#c8d4e8", family="Inter"),
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="#2a3555", x=0.01, y=0.98),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    for i in range(1, 5):
        fig.update_xaxes(gridcolor="#1e2a40", row=i, col=1)
        fig.update_yaxes(gridcolor="#1e2a40", row=i, col=1)

    st.plotly_chart(fig, use_container_width=True)

    # Correlation heatmap
    if st.checkbox("Hiển thị ma trận tương quan (Heatmap)", key="show_heatmap"):
        corr_cols = ["Close", "DXY_Close", "FED_Rate", "RSI_14", "MACD", "BB_Pct", "ATR_14"]
        corr_cols = [c for c in corr_cols if c in df.columns]
        corr = df[corr_cols].corr()

        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            title="Ma trận tương quan – Giá vàng & Chỉ báo",
        )
        fig_corr.update_layout(
            paper_bgcolor="#0a0e1a",
            font=dict(color="#c8d4e8"),
            height=450,
        )
        st.plotly_chart(fig_corr, use_container_width=True)


# ═══════════════════════════════════════════
# TAB 2: PREDICTION
# ═══════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Dự đoán biến động giá vàng</div>',
                unsafe_allow_html=True)

    model = load_model(model_choice)

    if model is None:
        st.warning(f"""
        ⚠️ Mô hình **{model_choice}** chưa được huấn luyện.
        
        Chạy training trước:
        ```bash
        python -c "
        from src.utils import load_processed_data
        from src.models import train_all_models
        df = load_processed_data('gold_features.csv')
        train_all_models(df)
        "
        ```
        """)
    else:
        # Summary of last 5 rows
        available_feats = [c for c in FEATURE_COLS if c in df.columns]
        X_recent = df[available_feats].dropna().tail(10)

        # Latest prediction
        latest_X      = X_recent.iloc[[-1]]
        latest_pred   = int(model.predict(latest_X)[0])
        latest_date   = latest_X.index[-1]

        st.markdown(f"""
        <div style='text-align:center; margin: 20px 0'>
            <div style='color:#8a9bb8; font-size:0.9rem; margin-bottom:8px'>
                Dự đoán cho ngày <b>{(latest_date + pd.Timedelta(days=1)).strftime("%d/%m/%Y")}</b>
                (dựa trên dữ liệu ngày {latest_date.strftime("%d/%m/%Y")})
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_pred, col_info = st.columns([1, 2])
        with col_pred:
            if latest_pred == 1:
                st.markdown('<div class="pred-up">📈 TĂNG ↑</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="pred-down">📉 GIẢM ↓</div>', unsafe_allow_html=True)

            # Probability if available
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(latest_X)[0]
                prob_up   = prob[1] if len(prob) > 1 else prob[0]
                prob_down = prob[0] if len(prob) > 1 else 1 - prob[0]
                st.markdown(f"""
                <div style='margin-top:16px; text-align:center'>
                    <div style='color:#8a9bb8; font-size:0.85rem'>Xác suất dự đoán</div>
                    <div style='margin-top:8px'>
                        <span style='color:#00c9a7; font-weight:600'>TĂNG: {prob_up*100:.1f}%</span>
                        &nbsp;&nbsp;
                        <span style='color:#f6737a; font-weight:600'>GIẢM: {prob_down*100:.1f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with col_info:
            st.markdown("**Tín hiệu chỉ báo hiện tại:**")
            last = df.iloc[-1]
            indicator_data = {
                "Chỉ báo": ["Giá đóng cửa", "RSI(14)", "MACD Hist", "BB %B", "EMA 20>50", "DXY"],
                "Giá trị": [
                    f"${float(last.get('Close', 0)):,.2f}",
                    f"{float(last.get('RSI_14', 0)):.1f}",
                    f"{float(last.get('MACD_Hist', 0)):.3f}",
                    f"{float(last.get('BB_Pct', 0)):.3f}",
                    "✅ Có" if int(last.get('EMA_20_50_Cross', 0)) == 1 else "❌ Không",
                    f"{float(last.get('DXY_Close', 0)):.2f}",
                ],
                "Tín hiệu": [
                    "—",
                    "🔴 Overbought" if float(last.get("RSI_14", 50)) > 70 else
                    ("🟢 Oversold" if float(last.get("RSI_14", 50)) < 30 else "🟡 Neutral"),
                    "🟢 Bullish" if float(last.get("MACD_Hist", 0)) > 0 else "🔴 Bearish",
                    "🔴 Near UB" if float(last.get("BB_Pct", 0.5)) > 0.9 else
                    ("🟢 Near LB" if float(last.get("BB_Pct", 0.5)) < 0.1 else "🟡 Mid"),
                    "🟢 Bullish" if int(last.get("EMA_20_50_Cross", 0)) == 1 else "🔴 Bearish",
                    "🔴 USD Strong" if float(last.get("DXY_Close", 100)) > 104 else "🟢 USD Weak",
                ],
            }
            st.dataframe(
                pd.DataFrame(indicator_data),
                use_container_width=True, hide_index=True,
            )

        # Historical prediction accuracy (last 100 rows)
        st.markdown('<div class="section-header">Kiểm tra dự đoán trên 60 ngày gần nhất</div>',
                    unsafe_allow_html=True)

        if "Target" in df.columns:
            X_hist = df[available_feats].dropna().tail(61).iloc[:-1]
            y_hist = df.loc[X_hist.index, "Target"]
            y_hist_pred = model.predict(X_hist)

            acc_hist = (y_hist.values == y_hist_pred).mean()

            hit_df = pd.DataFrame({
                "Date":     X_hist.index.strftime("%Y-%m-%d"),
                "Thực tế": ["📈 TĂNG" if v == 1 else "📉 GIẢM" for v in y_hist.values],
                "Dự đoán": ["📈 TĂNG" if v == 1 else "📉 GIẢM" for v in y_hist_pred],
                "Kết quả": ["✅" if a == b else "❌" for a, b in zip(y_hist.values, y_hist_pred)],
            }).tail(20)

            col_a, col_b = st.columns([1, 3])
            with col_a:
                st.metric("Độ chính xác (60 ngày)", f"{acc_hist*100:.1f}%")
            with col_b:
                st.dataframe(hit_df, use_container_width=True, hide_index=True,
                             height=350)


# ═══════════════════════════════════════════
# TAB 3: BACKTESTING
# ═══════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Mô phỏng chiến lược giao dịch</div>',
                unsafe_allow_html=True)

    model_bt = load_model(model_choice)

    if model_bt is None:
        st.warning("⚠️ Vui lòng huấn luyện mô hình trước khi chạy backtesting.")
    elif "Target" not in df.columns:
        st.warning("⚠️ Cần cột Target trong dữ liệu. Chạy feature pipeline trước.")
    else:
        available_feats = [c for c in FEATURE_COLS if c in df.columns]

        # Use last 2 years for backtesting
        two_years_ago = df.index[-1] - pd.DateOffset(years=2)
        df_bt_full = df[df.index >= two_years_ago].copy()
        X_bt = df_bt_full[available_feats].dropna()
        y_pred_bt = model_bt.predict(X_bt)
        df_bt_eval = df_bt_full.loc[X_bt.index].copy()

        # Run backtest
        from src.utils import compute_roi, max_drawdown

        df_bt_r = df_bt_eval.reset_index()
        capital = float(initial_capital)
        position = 0.0
        equity_curve = [capital]
        n_trades = 0
        in_pos = False
        commission = 0.001

        for i in range(len(df_bt_r) - 1):
            close = float(df_bt_r.loc[i, "Close"])
            signal = int(y_pred_bt[i])
            next_close = float(df_bt_r.loc[i + 1, "Close"])

            if signal == 1 and not in_pos:
                units = (capital * (1 - commission)) / close
                position = units
                capital = 0.0
                in_pos = True
                n_trades += 1
            elif signal == 0 and in_pos:
                capital = position * close * (1 - commission)
                position = 0.0
                in_pos = False
                n_trades += 1

            portfolio_val = position * next_close if in_pos else capital
            equity_curve.append(portfolio_val)

        last_price = float(df_bt_r.iloc[-1]["Close"])
        final_capital = (position * last_price * (1 - commission)) if in_pos else capital
        roi = (final_capital - initial_capital) / initial_capital * 100
        mdd = max_drawdown(np.array(equity_curve)) * 100

        bh_start = float(df_bt_r.iloc[0]["Close"])
        bh_final = initial_capital * (last_price / bh_start)
        bh_roi = (bh_final - initial_capital) / initial_capital * 100

        # KPI row
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("💰 Vốn ban đầu",   f"€{initial_capital:,.2f}")
        c2.metric("💎 Vốn cuối kỳ",   f"€{final_capital:,.2f}",
                  f"{roi:+.2f}%")
        c3.metric("📊 ROI Chiến lược", f"{roi:+.2f}%")
        c4.metric("📉 Max Drawdown",   f"{mdd:.2f}%")
        c5.metric("🔄 Số giao dịch",   str(n_trades))

        st.metric("Buy & Hold ROI (benchmark)", f"{bh_roi:+.2f}%")

        # Equity curve chart
        dates_bt = df_bt_eval.index[:len(equity_curve)]
        bh_eq    = initial_capital * (df_bt_eval["Close"].values[:len(equity_curve)] / bh_start)

        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(
            x=dates_bt, y=equity_curve,
            name="Strategy", line=dict(color="#00c9a7", width=2.5),
            fill="tozeroy", fillcolor="rgba(0,201,167,0.08)",
        ))
        fig_bt.add_trace(go.Scatter(
            x=dates_bt, y=bh_eq,
            name="Buy & Hold", line=dict(color="#f6737a", width=2, dash="dash"),
        ))
        fig_bt.add_hline(y=initial_capital, line_dash="dot",
                         line_color="gray", opacity=0.5,
                         annotation_text=f"Vốn ban đầu €{initial_capital:,.0f}")
        fig_bt.update_layout(
            title="Equity Curve – 2 năm gần nhất",
            height=420,
            paper_bgcolor="#0a0e1a",
            plot_bgcolor="#0d1117",
            font=dict(color="#c8d4e8", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0.4)"),
            xaxis=dict(gridcolor="#1e2a40"),
            yaxis=dict(gridcolor="#1e2a40", title="Giá trị danh mục (€)"),
        )
        st.plotly_chart(fig_bt, use_container_width=True)

        # Drawdown chart
        eq_arr   = np.array(equity_curve)
        cum_max  = np.maximum.accumulate(eq_arr)
        dd_arr   = (eq_arr - cum_max) / cum_max * 100

        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(
            x=dates_bt, y=dd_arr,
            name="Drawdown",
            fill="tozeroy", fillcolor="rgba(246,115,122,0.25)",
            line=dict(color="#f6737a", width=1.5),
        ))
        fig_dd.update_layout(
            title="Drawdown (%) theo thời gian",
            height=260,
            paper_bgcolor="#0a0e1a",
            plot_bgcolor="#0d1117",
            font=dict(color="#c8d4e8"),
            xaxis=dict(gridcolor="#1e2a40"),
            yaxis=dict(gridcolor="#1e2a40", title="Drawdown (%)"),
        )
        st.plotly_chart(fig_dd, use_container_width=True)


# ═══════════════════════════════════════════
# TAB 4: XAI / SHAP
# ═══════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">Giải thích mô hình (XAI) với SHAP</div>',
                unsafe_allow_html=True)

    model_xai = load_model(model_choice)
    available_feats = [c for c in FEATURE_COLS if c in df.columns]

    if model_xai is None:
        st.warning("⚠️ Vui lòng huấn luyện mô hình trước.")
    else:
        # Check for saved SHAP figures
        shap_rf_fig   = FIGURES_DIR / "shap_rf_summary.png"
        shap_rf_bar   = FIGURES_DIR / "shap_rf_bar.png"

        if shap_rf_fig.exists():
            col_l, col_r = st.columns(2)
            with col_l:
                st.image(str(shap_rf_fig),
                         caption="SHAP Beeswarm – Feature Impact",
                         use_container_width=True)
            with col_r:
                if shap_rf_bar.exists():
                    st.image(str(shap_rf_bar),
                             caption="SHAP Bar – Mean |Value|",
                             use_container_width=True)
        else:
            # Compute SHAP on-the-fly for RF models
            clf_name = model_choice.replace("rf", "random_forest")
            is_tree_model = any(
                hasattr(model_xai, attr)
                for attr in ["feature_importances_", "estimators_"]
            )
            if is_tree_model or "rf" in model_choice.lower() or "forest" in model_choice.lower():
                with st.spinner("🔮 Đang tính SHAP values (Tree)..."):
                    try:
                        clf_inner = model_xai
                        X_shap = df[available_feats].dropna().tail(300)
                        explainer   = shap.TreeExplainer(clf_inner)
                        shap_values = explainer.shap_values(X_shap)
                        if isinstance(shap_values, list):
                            sv = shap_values[1]
                        else:
                            sv = shap_values

                        fig_s, ax = plt.subplots(figsize=(10, 7))
                        fig_s.patch.set_facecolor("#0d1117")
                        ax.set_facecolor("#0d1117")
                        shap.summary_plot(sv, X_shap, show=False, max_display=15,
                                          color_bar=True)
                        plt.title("SHAP Feature Importance",
                                  color="white", fontsize=13)
                        plt.tight_layout()
                        st.pyplot(fig_s)
                        plt.close()
                    except Exception as e:
                        st.error(f"Lỗi SHAP: {e}")
            else:
                st.info("ℹ️ SHAP cho SVM yêu cầu thời gian tính toán lâu hơn. "
                        "Chạy notebook 04 để xuất SHAP plot trước.")

        # Feature Importance từ RF
        if hasattr(model_xai, "feature_importances_"):
            st.markdown('<div class="section-header">Feature Importance (RF)</div>',
                        unsafe_allow_html=True)
            fi_df = pd.DataFrame({
                "Feature":    available_feats,
                "Importance": model_xai.feature_importances_,
            }).sort_values("Importance", ascending=True)

            fig_fi = go.Figure(go.Bar(
                x=fi_df["Importance"],
                y=fi_df["Feature"],
                orientation="h",
                marker=dict(
                    color=fi_df["Importance"],
                    colorscale="Viridis",
                ),
            ))
            fig_fi.update_layout(
                title="Random Forest – Feature Importance",
                height=550,
                paper_bgcolor="#0a0e1a",
                plot_bgcolor="#0d1117",
                font=dict(color="#c8d4e8", family="Inter"),
                xaxis=dict(gridcolor="#1e2a40", title="Importance"),
                yaxis=dict(gridcolor="#1e2a40"),
            )
            st.plotly_chart(fig_fi, use_container_width=True)

# ─────────────────────────────────────────
# Footer
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#3a4a66; font-size:0.8rem; padding:8px'>
    🥇 Gold Price Predictor · SVM & Random Forest · yfinance · pandas-ta · SHAP · Streamlit
</div>
""", unsafe_allow_html=True)
