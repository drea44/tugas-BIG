import inspect
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Penjualan & Inventori Apotek",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_HAS_CONTAINER_KEY = "key" in inspect.signature(st.container).parameters


def card_box(key_name: str):
    if _HAS_CONTAINER_KEY:
        return st.container(border=True, key=f"card_{key_name}")
    return st.container(border=True)


# ==============================================================================
# 2. CLEAN EDITORIAL BI THEME (ZERO AI-SLOP, FORCE LIGHT MODE)
# ==============================================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            color-scheme: light !important;
        }

        /* Sembunyikan chrome bawaan Streamlit */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }

        /* Kanvas & Tipografi Global */
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            background-color: #FAFAFA !important;
            color: #09090B !important;
            -webkit-font-smoothing: antialiased;
        }
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 2.5rem !important;
            padding-right: 2.5rem !important;
            max-width: 1360px !important;
            margin: 0 auto !important;
        }

        /* Paksa semua Card Container tetap Putih Bersih meski browser/app sempat Dark Mode */
        [data-testid="stVerticalBlockBorderWrapper"],
        div[class*="st-key-card_"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E4E4E7 !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(9, 9, 11, 0.03) !important;
            padding: 1.15rem 1.25rem !important;
        }
        div[class*="st-key-card_filter"] {
            padding: 0.85rem 1.15rem !important;
            margin-bottom: 1.25rem !important;
        }

        /* Paksa Multiselect & Dropdown ke Light Mode Bersih (tanpa kotak hitam & tag merah) */
        .stApp [data-testid="stMultiSelect"] label {
            display: none !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
            background-color: #FAFAFA !important;
            border: 1px solid #D4D4D8 !important;
            border-radius: 7px !important;
            color: #09090B !important;
            min-height: 36px !important;
            transition: border-color 0.15s ease;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div:hover {
            border-color: #A1A1AA !important;
            background-color: #FFFFFF !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] input {
            color: #09090B !important;
            -webkit-text-fill-color: #09090B !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            background-color: #F4F4F5 !important;
            border: 1px solid #E4E4E7 !important;
            border-radius: 5px !important;
            color: #18181B !important;
            height: 24px !important;
            margin: 2px 4px 2px 0 !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] span {
            color: #18181B !important;
            font-size: 0.77rem !important;
            font-weight: 500 !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] svg {
            fill: #52525B !important;
            color: #52525B !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E4E4E7 !important;
            border-radius: 8px !important;
            box-shadow: 0 8px 24px rgba(9, 9, 11, 0.08) !important;
        }
        div[data-baseweb="popover"] li[role="option"] {
            color: #18181B !important;
            font-size: 0.83rem !important;
        }
        div[data-baseweb="popover"] li[role="option"]:hover {
            background-color: #F4F4F5 !important;
        }

        /* Tombol Unduh CSV di Toolbar */
        .stDownloadButton button {
            background-color: #18181B !important;
            color: #FFFFFF !important;
            border: 1px solid #18181B !important;
            border-radius: 7px !important;
            font-weight: 500 !important;
            font-size: 0.8rem !important;
            height: 36px !important;
            padding: 0 0.95rem !important;
            transition: background-color 0.15s ease !important;
        }
        .stDownloadButton button:hover {
            background-color: #27272A !important;
            border-color: #27272A !important;
        }
        .stDownloadButton button p {
            color: #FFFFFF !important;
            font-size: 0.8rem !important;
            margin: 0 !important;
        }

        /* Top Page Header (Bersih Langsung di Kanvas, Tanpa Box & Tanpa Logo Fake) */
        .page-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 1rem;
            padding-bottom: 1.15rem;
            margin-bottom: 1.1rem;
            border-bottom: 1px solid #E4E4E7;
        }
        .page-context {
            font-size: 0.74rem;
            font-weight: 500;
            color: #71717A;
            margin-bottom: 0.3rem;
            letter-spacing: 0.01em;
        }
        .page-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #09090B;
            letter-spacing: -0.03em;
            line-height: 1.2;
            margin: 0;
        }
        .page-meta {
            font-size: 0.82rem;
            color: #52525B;
            margin-top: 0.35rem;
            font-variant-numeric: tabular-nums;
        }
        .page-meta span.sep {
            color: #D4D4D8;
            margin: 0 0.45rem;
        }
        .score-summary {
            display: inline-flex;
            align-items: center;
            gap: 0.65rem;
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 8px;
            padding: 0.5rem 0.85rem;
            font-size: 0.8rem;
            color: #3F3F46;
            font-weight: 500;
        }
        .score-dots {
            display: inline-flex;
            gap: 4px;
            align-items: center;
        }
        .s-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .s-dot-ok { background-color: #059669; }
        .s-dot-no { background-color: #DC2626; }

        /* Label Filter di Toolbar */
        .tb-label {
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #71717A;
            margin-bottom: 0.35rem;
        }

        /* 5 KPI Cards (Satu CSS Grid agar Tinggi 100% Seragam) */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.6rem;
        }
        @media (max-width: 1120px) {
            .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 720px) {
            .kpi-grid { grid-template-columns: repeat(1, minmax(0, 1fr)); }
        }
        .kpi-item {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 2px rgba(9, 9, 11, 0.03);
            transition: border-color 0.15s ease;
        }
        .kpi-item:hover {
            border-color: #D4D4D8;
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.75rem;
            font-weight: 500;
            color: #52525B;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .kpi-val {
            font-size: 1.6rem;
            font-weight: 700;
            color: #09090B;
            letter-spacing: -0.03em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.3rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #52525B;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.85rem;
        }
        .kpi-foot {
            border-top: 1px solid #F4F4F5;
            padding-top: 0.55rem;
            font-size: 0.72rem;
            color: #71717A;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Status Indikator Minimalis (Dot + Teks, Tanpa Pill Mencolok) */
        .st-ind {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .st-ind::before {
            content: "";
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
        }
        .st-ok { color: #047857; }
        .st-ok::before { background-color: #059669; }
        .st-no { color: #B91C1C; }
        .st-no::before { background-color: #DC2626; }

        /* Section Bar (Pakai div agar tidak dibajak H1/H2 Streamlit) */
        .sec-bar {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 1.65rem 0 0.75rem 0;
        }
        .sec-title {
            font-size: 0.98rem;
            font-weight: 600;
            color: #09090B;
            letter-spacing: -0.015em;
        }
        .sec-desc {
            font-size: 0.78rem;
            color: #71717A;
        }

        /* Judul di Dalam Kartu Grafik */
        .card-head {
            margin-bottom: 0.35rem;
        }
        .card-title {
            font-size: 0.9rem;
            font-weight: 600;
            color: #09090B;
            letter-spacing: -0.01em;
        }
        .card-sub {
            font-size: 0.76rem;
            color: #71717A;
            margin-top: 2px;
        }

        /* Grid Metrik Evaluasi Model */
        .eval-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.6rem;
            margin-top: 0.9rem;
        }
        .eval-cell {
            background-color: #FAFAFA;
            border: 1px solid #E4E4E7;
            border-radius: 8px;
            padding: 0.68rem 0.85rem;
        }
        .eval-lbl {
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #71717A;
        }
        .eval-num {
            font-size: 1.02rem;
            font-weight: 700;
            color: #09090B;
            font-variant-numeric: tabular-nums;
            margin-top: 2px;
        }

        /* Tabel Bersih */
        .clean-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.81rem;
            margin-top: 0.4rem;
        }
        .clean-table thead th {
            text-align: left;
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #71717A;
            padding: 0.6rem 0.75rem;
            border-bottom: 1px solid #E4E4E7;
            background-color: #FAFAFA;
        }
        .clean-table tbody td {
            padding: 0.68rem 0.75rem;
            border-bottom: 1px solid #F4F4F5;
            color: #18181B;
            vertical-align: middle;
        }
        .clean-table tbody tr:last-child td {
            border-bottom: none;
        }
        .clean-table tbody tr:hover {
            background-color: #FAFAFA;
        }
        .t-right { text-align: right !important; }
        .t-num { font-variant-numeric: tabular-nums; font-weight: 500; }
        .t-muted { color: #71717A; font-size: 0.74rem; }

        /* Kartu Rekomendasi (CSS Grid Seragam, Aksen Garis Kiri Halus) */
        .action-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1rem;
        }
        @media (max-width: 960px) {
            .action-grid { grid-template-columns: 1fr; }
        }
        .action-card {
            background-color: #FFFFFF;
            border: 1px solid #E4E4E7;
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 1px 2px rgba(9, 9, 11, 0.03);
        }
        .ac-high { border-left: 3px solid #DC2626; }
        .ac-med  { border-left: 3px solid #D97706; }
        .ac-ok   { border-left: 3px solid #059669; }
        .ac-kicker {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #71717A;
            margin-bottom: 0.35rem;
        }
        .ac-title {
            font-size: 0.9rem;
            font-weight: 600;
            color: #09090B;
            margin-bottom: 0.45rem;
        }
        .ac-text {
            font-size: 0.81rem;
            color: #52525B;
            line-height: 1.55;
            margin: 0;
        }
        .ac-text strong {
            color: #18181B;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 3. HELPER FORMATTER & LOAD DATA
# ==============================================================================
def fmt_rp(val: float) -> str:
    return f"Rp {val:,.0f}".replace(",", ".")


def fmt_rp_short(val: float) -> str:
    if abs(val) >= 1_000_000_000:
        return f"Rp {val / 1_000_000_000:.2f} M".replace(".", ",")
    if abs(val) >= 1_000_000:
        return f"Rp {val / 1_000_000:.2f} Jt".replace(".", ",")
    if abs(val) >= 1_000:
        return f"Rp {val / 1_000:.0f} Rb".replace(".", ",")
    return fmt_rp(val)


def status_dot(status: str) -> str:
    if status == "TERCAPAI":
        return '<span class="st-ind st-ok">Tercapai</span>'
    return '<span class="st-ind st-no">Belum Tercapai</span>'


@st.cache_data
def load_data():
    df_transaksi = pd.read_csv("vw_dataset_penjualan.csv", sep=None, engine="python")
    with open("data_pendukung_stok_obat.json", "r", encoding="utf-8") as f:
        df_stok = pd.DataFrame(json.load(f))

    df_transaksi["kode_produk"] = df_transaksi["kode_produk"].astype(str)
    df_stok["kode_produk"] = df_stok["kode_produk"].astype(str)

    df = pd.merge(
        df_transaksi,
        df_stok[["kode_produk", "stok_awal", "stok_akhir", "stok_minimum", "status_stok", "lokasi_rak"]],
        on="kode_produk",
        how="left",
    )
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["bulan"] = df["tanggal"].dt.to_period("M").astype(str)
    df["minggu_mulai"] = df["tanggal"].dt.to_period("W-SUN").apply(lambda r: r.start_time)
    return df, df_stok


try:
    df_raw, df_stok_raw = load_data()
except Exception as e:
    st.error(
        f"Gagal memuat dataset: {e}. Pastikan 'vw_dataset_penjualan.csv' dan "
        "'data_pendukung_stok_obat.json' berada di direktori yang sama dengan app.py."
    )
    st.stop()


# ==============================================================================
# 4. STATE FILTER & PRA-HITUNG (AGAR HEADER DI ATAS TETAP DINAMIS)
# ==============================================================================
bulan_list = sorted(df_raw["bulan"].unique())
status_batch_list = sorted(df_raw["status_expired"].dropna().unique())

if "flt_bulan" not in st.session_state:
    st.session_state.flt_bulan = bulan_list
if "flt_batch" not in st.session_state:
    st.session_state.flt_batch = status_batch_list

# Placeholder header & toolbar agar urutan visual: Header -> Filter -> KPI
header_slot = st.empty()

with card_box("filter"):
    c_f1, c_f2, c_btn = st.columns([2.3, 2.1, 1.1], gap="medium", vertical_alignment="bottom")
    with c_f1:
        st.markdown('<div class="tb-label">Periode Bulan</div>', unsafe_allow_html=True)
        selected_bulan = st.multiselect(
            "Periode Bulan",
            options=bulan_list,
            default=bulan_list,
            label_visibility="collapsed",
        )
    with c_f2:
        st.markdown('<div class="tb-label">Status Batch Produk</div>', unsafe_allow_html=True)
        selected_batch = st.multiselect(
            "Status Batch",
            options=status_batch_list,
            default=status_batch_list,
            label_visibility="collapsed",
        )
    with c_btn:
        export_slot = st.empty()

df = df_raw[
    (df_raw["bulan"].isin(selected_bulan)) & (df_raw["status_expired"].isin(selected_batch))
].copy()

if df.empty:
    header_slot.markdown(
        """
        <div class="page-header">
            <div>
                <div class="page-context">Apotek Analytics · Balanced Scorecard</div>
                <div class="page-title">Dashboard Penjualan & Inventori Apotek</div>
                <div class="page-meta">Pilih minimal satu bulan dan status batch untuk menampilkan data.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning("Tidak ada transaksi pada kombinasi filter yang dipilih.")
    st.stop()


# ==============================================================================
# 5. PERHITUNGAN 5 KPI & MODEL RANDOM FOREST
# ==============================================================================
# KPI 1: Omzet & Laba Kotor
target_omzet = 30_000_000
target_laba = 9_000_000
total_omzet = float(df["total_penjualan"].sum())
total_laba = float(df["laba"].sum())
status_kpi1 = "TERCAPAI" if (total_omzet >= target_omzet and total_laba >= target_laba) else "TIDAK TERCAPAI"

# KPI 2: Margin Laba Bersih (%)
target_margin = 30.00
margin_laba = (total_laba / total_omzet) * 100 if total_omzet > 0 else 0.0
status_kpi2 = "TERCAPAI" if margin_laba >= target_margin else "TIDAK TERCAPAI"

# KPI 3: Kesiapan Stok Top 10 Produk Laba Tertinggi
top10_produk = (
    df.groupby(["nama_produk", "status_stok", "lokasi_rak"], dropna=False)
    .agg(
        total_unit=("jumlah", "sum"),
        total_omzet=("total_penjualan", "sum"),
        total_laba=("laba", "sum"),
        stok_akhir=("stok_akhir", "first"),
        stok_minimum=("stok_minimum", "first"),
    )
    .reset_index()
    .sort_values(by="total_laba", ascending=False)
    .head(10)
)
top10_menipis = top10_produk[top10_produk["status_stok"] == "Stok Menipis"]
status_kpi3 = "TERCAPAI" if len(top10_menipis) == 0 else "TIDAK TERCAPAI"

# KPI 4: Rasio Penjualan Batch Expired
kpi_batch = (
    df.groupby("status_expired")
    .agg(
        jumlah_transaksi=("id_fakta", "count"),
        total_unit=("jumlah", "sum"),
        total_omzet=("total_penjualan", "sum"),
    )
    .reset_index()
)
kpi_batch["persentase_omzet"] = (kpi_batch["total_omzet"] / total_omzet) * 100
exp_row = kpi_batch[kpi_batch["status_expired"] == "Expired"]
realisasi_expired_pct = float(exp_row["persentase_omzet"].values[0]) if not exp_row.empty else 0.0
realisasi_expired_rp = float(exp_row["total_omzet"].values[0]) if not exp_row.empty else 0.0
status_kpi4 = "TERCAPAI" if realisasi_expired_pct == 0 else "TIDAK TERCAPAI"

# KPI 5: Peramalan Pendapatan Mingguan (Random Forest Regressor)
weekly_df = (
    df_raw.groupby("minggu_mulai")
    .agg(
        total_pendapatan=("total_penjualan", "sum"),
        total_laba=("laba", "sum"),
        jumlah_hari_aktif=("tanggal", "nunique"),
    )
    .reset_index()
    .sort_values("minggu_mulai")
    .reset_index(drop=True)
)
weekly_full = weekly_df[weekly_df["jumlah_hari_aktif"] >= 5].copy().reset_index(drop=True)
weekly_full["minggu_ke"] = np.arange(1, len(weekly_full) + 1)
weekly_full["bulan_num"] = weekly_full["minggu_mulai"].dt.month
weekly_full["lag_1_minggu"] = weekly_full["total_pendapatan"].shift(1)
weekly_full["lag_2_minggu"] = weekly_full["total_pendapatan"].shift(2)
weekly_full["rolling_2_minggu"] = weekly_full["total_pendapatan"].rolling(2).mean()
df_model = weekly_full.dropna().reset_index(drop=True)
fitur = ["minggu_ke", "bulan_num", "jumlah_hari_aktif", "lag_1_minggu", "lag_2_minggu", "rolling_2_minggu"]

split = len(df_model) - 3
X_train, X_test = df_model[fitur].iloc[:split], df_model[fitur].iloc[split:]
y_train, y_test = df_model["total_pendapatan"].iloc[:split], df_model["total_pendapatan"].iloc[split:]

rf_eval = RandomForestRegressor(n_estimators=100, random_state=42)
rf_eval.fit(X_train, y_train)
y_pred_test = rf_eval.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
mape = np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100
r2 = r2_score(y_test, y_pred_test)

full_rf = RandomForestRegressor(n_estimators=100, random_state=42)
full_rf.fit(df_model[fitur], df_model["total_pendapatan"])

target_mingguan = 2_500_000
history = weekly_full[["minggu_mulai", "minggu_ke", "total_pendapatan"]].copy()
prediksi_list = []
for step in range(1, 3):
    next_w = history["minggu_mulai"].max() + pd.Timedelta(days=7)
    next_k = history["minggu_ke"].max() + 1
    X_next = pd.DataFrame(
        [
            {
                "minggu_ke": next_k,
                "bulan_num": next_w.month,
                "jumlah_hari_aktif": 7,
                "lag_1_minggu": history["total_pendapatan"].iloc[-1],
                "lag_2_minggu": history["total_pendapatan"].iloc[-2],
                "rolling_2_minggu": history["total_pendapatan"].iloc[-2:].mean(),
            }
        ]
    )
    pred_rev = float(full_rf.predict(X_next)[0])
    prediksi_list.append(
        {
            "Horizon": f"Minggu +{step}",
            "Periode": f"{next_w.strftime('%d %b')} – {(next_w + pd.Timedelta(days=6)).strftime('%d %b %Y')}",
            "Awal_Minggu": next_w,
            "Prediksi_Pendapatan": pred_rev,
            "Target_Mingguan": target_mingguan,
            "Status": "TERCAPAI" if pred_rev >= target_mingguan else "TIDAK TERCAPAI",
        }
    )
    history = pd.concat(
        [history, pd.DataFrame({"minggu_mulai": [next_w], "minggu_ke": [next_k], "total_pendapatan": [pred_rev]})],
        ignore_index=True,
    )

df_pred = pd.DataFrame(prediksi_list)
status_kpi5 = "TERCAPAI" if (df_pred["Prediksi_Pendapatan"] >= target_mingguan).all() else "TIDAK TERCAPAI"
all_statuses = [status_kpi1, status_kpi2, status_kpi3, status_kpi4, status_kpi5]
tercapai_count = sum(s == "TERCAPAI" for s in all_statuses)

ringkasan_kpi = pd.DataFrame(
    [
        {"Kode": "KPI 1", "Perspektif": "Keuangan", "Indikator": "Total Omzet & Laba Kotor", "Target": "Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt", "Realisasi": f"Omzet {fmt_rp(total_omzet)} | Laba {fmt_rp(total_laba)}", "Status": status_kpi1},
        {"Kode": "KPI 2", "Perspektif": "Keuangan", "Indikator": "Margin Laba Bersih (%)", "Target": "≥ 30,00%", "Realisasi": f"{margin_laba:.2f}%".replace(".", ","), "Status": status_kpi2},
        {"Kode": "KPI 3", "Perspektif": "Proses Internal", "Indikator": "Kesiapan Stok Top 10 Produk", "Target": "0 Produk Stok Menipis", "Realisasi": f"{len(top10_menipis)} Produk Stok Menipis", "Status": status_kpi3},
        {"Kode": "KPI 4", "Perspektif": "Proses Internal", "Indikator": "Rasio Penjualan Batch Expired", "Target": "0,00%", "Realisasi": f"{realisasi_expired_pct:.2f}% ({fmt_rp(realisasi_expired_rp)})".replace(".", ",", 1), "Status": status_kpi4},
        {"Kode": "KPI 5", "Perspektif": "Keuangan (Prediktif)", "Indikator": "Proyeksi Pendapatan Mingguan", "Target": "≥ Rp 2.500.000 / minggu", "Realisasi": f"W+1: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[0])} | W+2: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Status": status_kpi5},
    ]
)

# Isi Header di posisi paling atas & tombol export di toolbar
tgl_min = df["tanggal"].min().strftime("%d %b %Y")
tgl_max = df["tanggal"].max().strftime("%d %b %Y")
dots_html = "".join(
    f'<span class="s-dot {"s-dot-ok" if s == "TERCAPAI" else "s-dot-no"}"></span>'
    for s in all_statuses
)

header_slot.markdown(
    f"""
    <div class="page-header">
        <div>
            <div class="page-context">Apotek Analytics · Balanced Scorecard · Kelompok 6</div>
            <div class="page-title">Kinerja Penjualan & Inventori Apotek</div>
            <div class="page-meta">
                {tgl_min} – {tgl_max}
                <span class="sep">•</span>{len(df):,} transaksi
                <span class="sep">•</span>{int(df['jumlah'].sum()):,} unit terjual
                <span class="sep">•</span>{df['kode_produk'].nunique()} SKU aktif
            </div>
        </div>
        <div class="score-summary">
            <span class="score-dots">{dots_html}</span>
            <span><strong>{tercapai_count} dari 5</strong> KPI tercapai</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

export_slot.download_button(
    label="Unduh Rekap (.csv)",
    data=ringkasan_kpi.to_csv(index=False).encode("utf-8"),
    file_name="rekapitulasi_5_kpi_apotek.csv",
    mime="text/csv",
    use_container_width=True,
)


# ==============================================================================
# 6. BARIS 5 KARTU KPI (UNIFIED CSS GRID — TINGGI SERAGAM)
# ==============================================================================
kpi3_sub = (
    f"{top10_menipis.iloc[0]['nama_produk']} · sisa {int(top10_menipis.iloc[0]['stok_akhir'])} unit"
    if not top10_menipis.empty
    else "Seluruh Top 10 aman"
)

kpi_cards = [
    ("Total Omzet", fmt_rp_short(total_omzet), f"Laba kotor {fmt_rp_short(total_laba)}", "Target ≥ Rp 30 Jt · Laba ≥ Rp 9 Jt", status_kpi1),
    ("Margin Laba", f"{margin_laba:.2f}%".replace(".", ","), f"{margin_laba - target_margin:+.2f} pp vs target".replace(".", ","), "Target ≥ 30,00%", status_kpi2),
    ("Stok Top 10", f"{len(top10_menipis)} Produk", kpi3_sub, "Target 0 produk menipis", status_kpi3),
    ("Batch Expired", f"{realisasi_expired_pct:.2f}%".replace(".", ","), f"Nilai {fmt_rp(realisasi_expired_rp)}", "Target 0,00% penjualan expired", status_kpi4),
    ("Proyeksi W+1", fmt_rp_short(df_pred["Prediksi_Pendapatan"].iloc[0]), f"W+2: {fmt_rp_short(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Target ≥ Rp 2,50 Jt / minggu", status_kpi5),
]

kpi_html_items = ""
for lbl, val, sub, foot, stat in kpi_cards:
    kpi_html_items += f"""
    <div class="kpi-item">
        <div>
            <div class="kpi-top">
                <span class="kpi-label">{lbl}</span>
                {status_dot(stat)}
            </div>
            <div class="kpi-val">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        <div class="kpi-foot">{foot}</div>
    </div>
    """

st.markdown(f'<div class="kpi-grid">{kpi_html_items}</div>', unsafe_allow_html=True)


# ==============================================================================
# 7. BAGIAN KINERJA KEUANGAN & INVENTORI (GRID 2x2)
# ==============================================================================
st.markdown(
    """
    <div class="sec-bar">
        <div class="sec-title">Kinerja Keuangan & Kesiapan Inventori</div>
        <div class="sec-desc">KPI 1 – KPI 4 · Profitabilitas bulanan, stok kontributor laba, dan kualitas batch</div>
    </div>
    """,
    unsafe_allow_html=True,
)

PLOTLY_CFG = {"displayModeBar": False}
BASE_LAYOUT = dict(
    font=dict(family="Inter, sans-serif", color="#52525B", size=11.5),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(bgcolor="#18181B", font_color="#FFFFFF", font_size=12, bordercolor="#18181B"),
)

monthly_kpi = df.groupby("bulan")[["total_penjualan", "laba"]].sum().reset_index()
monthly_kpi["margin_pct"] = (monthly_kpi["laba"] / monthly_kpi["total_penjualan"]) * 100

r1_c1, r1_c2 = st.columns(2, gap="medium")

with r1_c1:
    with card_box("kpi1"):
        st.markdown(
            """
            <div class="card-head">
                <div class="card-title">Tren Omzet & Laba Kotor Bulanan</div>
                <div class="card-sub">KPI 1 · Perbandingan pendapatan penjualan dan laba kotor tiap periode</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig1 = go.Figure()
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan"],
                y=monthly_kpi["total_penjualan"],
                name="Total Omzet",
                marker_color="#18181B",
                hovertemplate="<b>%{x}</b><br>Omzet: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan"],
                y=monthly_kpi["laba"],
                name="Laba Kotor",
                marker_color="#2563EB",
                hovertemplate="<b>%{x}</b><br>Laba: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.update_layout(
            **BASE_LAYOUT,
            barmode="group",
            bargap=0.34,
            bargroupgap=0.1,
            height=290,
            margin=dict(l=8, r=8, t=34, b=8),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=False, title=None, linecolor="#E4E4E7"),
            yaxis=dict(showgrid=True, gridcolor="#F4F4F5", title=None, tickprefix="Rp "),
        )
        st.plotly_chart(fig1, use_container_width=True, config=PLOTLY_CFG)

with r1_c2:
    with card_box("kpi2"):
        st.markdown(
            """
            <div class="card-head">
                <div class="card-title">Konsistensi Margin Laba Bersih (%)</div>
                <div class="card-sub">KPI 2 · Realisasi margin bulanan terhadap ambang target 30,00%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=monthly_kpi["bulan"],
                y=monthly_kpi["margin_pct"],
                mode="lines+markers+text",
                name="Margin Laba",
                text=[f"{v:.1f}%" for v in monthly_kpi["margin_pct"]],
                textposition="top center",
                textfont=dict(size=11, color="#18181B"),
                line=dict(color="#2563EB", width=2.5),
                marker=dict(size=7, color="#FFFFFF", line=dict(color="#2563EB", width=2.2)),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.06)",
                hovertemplate="<b>%{x}</b><br>Margin: %{y:.2f}%<extra></extra>",
            )
        )
        fig2.add_hline(
            y=target_margin,
            line_dash="dash",
            line_color="#DC2626",
            line_width=1.3,
            annotation_text="Target 30%",
            annotation_position="bottom right",
            annotation_font_color="#DC2626",
            annotation_font_size=11,
        )
        y_top = max(float(monthly_kpi["margin_pct"].max()) + 10, 42)
        fig2.update_layout(
            **BASE_LAYOUT,
            height=290,
            margin=dict(l=8, r=8, t=34, b=8),
            showlegend=False,
            xaxis=dict(showgrid=False, title=None, linecolor="#E4E4E7"),
            yaxis=dict(showgrid=True, gridcolor="#F4F4F5", title=None, ticksuffix="%", range=[0, y_top]),
        )
        st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CFG)

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
r2_c1, r2_c2 = st.columns([1.45, 1], gap="medium")

with r2_c1:
    with card_box("kpi3"):
        st.markdown(
            """
            <div class="card-head">
                <div class="card-title">Top 10 Produk Penyumbang Laba & Status Stok</div>
                <div class="card-sub">KPI 3 · Deteksi produk berkontribusi tinggi yang berisiko kehabisan stok</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        top10_plot = top10_produk.sort_values("total_laba", ascending=True)
        fig3 = px.bar(
            top10_plot,
            x="total_laba",
            y="nama_produk",
            color="status_stok",
            orientation="h",
            color_discrete_map={"Aman": "#334155", "Stok Menipis": "#DC2626"},
            custom_data=["total_unit", "stok_akhir", "lokasi_rak"],
        )
        fig3.update_traces(
            hovertemplate=(
                "<b>%{y}</b><br>Total Laba: Rp %{x:,.0f}<br>Terjual: %{customdata[0]} unit"
                "<br>Sisa Stok: %{customdata[1]} unit<br>Lokasi: %{customdata[2]}<extra></extra>"
            )
        )
        fig3.update_layout(
            **BASE_LAYOUT,
            height=330,
            margin=dict(l=8, r=12, t=34, b=8),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=True, gridcolor="#F4F4F5", title=None, tickprefix="Rp "),
            yaxis=dict(showgrid=False, title=None),
        )
        st.plotly_chart(fig3, use_container_width=True, config=PLOTLY_CFG)

with r2_c2:
    with card_box("kpi4"):
        st.markdown(
            """
            <div class="card-head">
                <div class="card-title">Komposisi Omzet per Status Batch</div>
                <div class="card-sub">KPI 4 · Proporsi transaksi produk aktif, non-batch, dan expired</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig4 = px.pie(
            kpi_batch,
            values="total_omzet",
            names="status_expired",
            hole=0.65,
            color="status_expired",
            color_discrete_map={"Aktif": "#18181B", "Non-Batch": "#CBD5E1", "Expired": "#DC2626"},
        )
        fig4.update_traces(
            textposition="outside",
            textinfo="percent",
            textfont=dict(size=11.5, color="#18181B"),
            hovertemplate="<b>%{label}</b><br>Omzet: Rp %{value:,.0f}<br>Proporsi: %{percent}<extra></extra>",
        )
        fig4.update_layout(
            **BASE_LAYOUT,
            height=330,
            margin=dict(l=8, r=8, t=22, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5, title=None),
            annotations=[
                dict(
                    text=f"<b style='color:#09090B'>{fmt_rp_short(total_omzet)}</b><br><span style='font-size:11px;color:#71717A'>Total Omzet</span>",
                    x=0.5,
                    y=0.5,
                    font_size=14,
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig4, use_container_width=True, config=PLOTLY_CFG)


# ==============================================================================
# 8. BAGIAN PERAMALAN PENDAPATAN MINGGUAN (KPI 5)
# ==============================================================================
st.markdown(
    """
    <div class="sec-bar">
        <div class="sec-title">Peramalan Pendapatan Mingguan</div>
        <div class="sec-desc">KPI 5 · Model Random Forest Regressor berbasis deret waktu minggu penuh (≥ 5 hari aktif)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

p_left, p_right = st.columns([1.45, 1], gap="medium")

with p_left:
    with card_box("kpi5_chart"):
        st.markdown(
            """
            <div class="card-head">
                <div class="card-title">Pendapatan Aktual & Proyeksi 2 Minggu Ke Depan</div>
                <div class="card-sub">Perbandingan tren historis dan proyeksi W+1 – W+2 terhadap target Rp 2,50 Jt/minggu</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig5 = go.Figure()
        fig5.add_trace(
            go.Scatter(
                x=weekly_full["minggu_mulai"],
                y=weekly_full["total_pendapatan"],
                mode="lines+markers",
                name="Aktual Mingguan",
                line=dict(color="#18181B", width=2.4),
                marker=dict(size=6, color="#18181B"),
                hovertemplate="<b>Minggu %{x|%d %b %Y}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig5.add_trace(
            go.Scatter(
                x=[weekly_full["minggu_mulai"].iloc[-1]] + list(df_pred["Awal_Minggu"]),
                y=[weekly_full["total_pendapatan"].iloc[-1]] + list(df_pred["Prediksi_Pendapatan"]),
                mode="lines+markers",
                name="Proyeksi W+1 & W+2",
                line=dict(color="#2563EB", width=2.4, dash="dash"),
                marker=dict(symbol="diamond", size=8, color="#2563EB"),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Proyeksi: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig5.add_hline(
            y=target_mingguan,
            line_dash="dot",
            line_color="#059669",
            line_width=1.4,
            annotation_text="Target Rp 2,5 Jt/minggu",
            annotation_position="bottom right",
            annotation_font_color="#059669",
            annotation_font_size=11,
        )
        fig5.update_layout(
            **BASE_LAYOUT,
            height=330,
            margin=dict(l=8, r=12, t=34, b=8),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=False, title=None, linecolor="#E4E4E7"),
            yaxis=dict(showgrid=True, gridcolor="#F4F4F5", title=None, tickprefix="Rp "),
        )
        st.plotly_chart(fig5, use_container_width=True, config=PLOTLY_CFG)

with p_right:
    with card_box("kpi5_eval"):
        st.markdown(
            """
            <div class="card-head">
                <div class="card-title">Hasil Proyeksi & Evaluasi Holdout</div>
                <div class="card-sub">Validasi akurasi model pada 3 minggu penuh terakhir</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pred_rows_html = ""
        for _, row in df_pred.iterrows():
            pred_rows_html += (
                f"<tr>"
                f"<td><strong>{row['Horizon']}</strong><br><span class='t-muted'>{row['Periode']}</span></td>"
                f"<td class='t-right t-num'>{fmt_rp(row['Prediksi_Pendapatan'])}</td>"
                f"<td class='t-right'>{status_dot(row['Status'])}</td>"
                f"</tr>"
            )
        st.markdown(
            f"""
            <table class="clean-table">
                <thead><tr><th>Periode</th><th class="t-right">Prediksi</th><th class="t-right">Status</th></tr></thead>
                <tbody>{pred_rows_html}</tbody>
            </table>
            <div class="eval-grid">
                <div class="eval-cell"><div class="eval-lbl">MAE</div><div class="eval-num">{fmt_rp(mae)}</div></div>
                <div class="eval-cell"><div class="eval-lbl">RMSE</div><div class="eval-num">{fmt_rp(rmse)}</div></div>
                <div class="eval-cell"><div class="eval-lbl">MAPE</div><div class="eval-num">{mape:.2f}%</div></div>
                <div class="eval-cell"><div class="eval-lbl">R² Score</div><div class="eval-num">{r2:.4f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 9. TINDAK LANJUT & REKAPITULASI 5 KPI
# ==============================================================================
st.markdown(
    """
    <div class="sec-bar">
        <div class="sec-title">Tindak Lanjut Operasional & Rekapitulasi KPI</div>
        <div class="sec-desc">Prioritas tindakan berbasis data dan ringkasan capaian Balanced Scorecard</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not top10_menipis.empty:
    top_risk = top10_menipis.iloc[0]
    rec1_desc = (
        f"Lakukan <i>reorder</i> segera untuk <strong>{top_risk['nama_produk']}</strong> "
        f"(laba {fmt_rp(top_risk['total_laba'])}, sisa {int(top_risk['stok_akhir'])} unit di {top_risk['lokasi_rak']}) "
        f"dan aktifkan peringatan otomatis saat stok menyentuh batas minimum."
    )
else:
    rec1_desc = "Seluruh Top 10 produk penyumbang laba pada filter aktif saat ini berada pada level stok aman."

st.markdown(
    f"""
    <div class="action-grid">
        <div class="action-card ac-high">
            <div class="ac-kicker">KPI 3 · Prioritas Segera</div>
            <div class="ac-title">Restock Produk Laba Tertinggi</div>
            <p class="ac-text">{rec1_desc}</p>
        </div>
        <div class="action-card ac-med">
            <div class="ac-kicker">KPI 4 · Pengendalian Batch</div>
            <div class="ac-title">Terapkan Rotasi FEFO & Blokir POS</div>
            <p class="ac-text">Masih tercatat <strong>{realisasi_expired_pct:.2f}% omzet ({fmt_rp(realisasi_expired_rp)})</strong> dari batch kedaluwarsa. Terapkan rotasi <strong>First Expired, First Out</strong> dengan peringatan 90 hari sebelum kedaluwarsa.</p>
        </div>
        <div class="action-card ac-ok">
            <div class="ac-kicker">KPI 1, 2 & 5 · Pertumbuhan</div>
            <div class="ac-title">Jaga Alokasi Pengadaan Mingguan</div>
            <p class="ac-text">Margin sehat di <strong>{margin_laba:.2f}%</strong> dengan proyeksi <strong>{fmt_rp_short(df_pred['Prediksi_Pendapatan'].min())} – {fmt_rp_short(df_pred['Prediksi_Pendapatan'].max())}/minggu</strong>. Fokuskan modal kerja pada SKU <i>fast-moving</i> bermargin tinggi.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with card_box("rekap"):
    st.markdown(
        """
        <div class="card-head">
            <div class="card-title">Rekapitulasi Evaluasi 5 KPI Balanced Scorecard</div>
            <div class="card-sub">Perbandingan target strategis dan realisasi aktual periode terfilter</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    kpi_rows_html = ""
    for _, row in ringkasan_kpi.iterrows():
        kpi_rows_html += (
            f"<tr>"
            f"<td><strong>{row['Kode']}</strong></td>"
            f"<td>{row['Perspektif']}</td>"
            f"<td>{row['Indikator']}</td>"
            f"<td>{row['Target']}</td>"
            f"<td class='t-num'>{row['Realisasi']}</td>"
            f"<td class='t-right'>{status_dot(row['Status'])}</td>"
            f"</tr>"
        )
    st.markdown(
        f"""
        <table class="clean-table">
            <thead>
                <tr>
                    <th>Kode</th>
                    <th>Perspektif</th>
                    <th>Indikator Kinerja</th>
                    <th>Target</th>
                    <th>Realisasi</th>
                    <th class="t-right">Status</th>
                </tr>
            </thead>
            <tbody>{kpi_rows_html}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
