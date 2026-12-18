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
# 1. KONFIGURASI HALAMAN (SINGLE-PAGE EXECUTIVE DASHBOARD, TANPA SIDEBAR)
# ==============================================================================
st.set_page_config(
    page_title="Executive Dashboard DWBI — Apotek",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


PLOTLY_CFG = {"displayModeBar": False}


def render_html(body: str, **_ignored):
    """Render blok HTML dengan aman.

    Markdown menganggap baris berindentasi >= 4 spasi (atau yang muncul setelah
    baris kosong) sebagai *code block*, sehingga HTML tampil sebagai teks mentah.
    Fungsi ini membuang indentasi & baris kosong sebelum dikirim ke Streamlit.
    """
    compact = "\n".join(line.strip() for line in body.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _supports_width(fn) -> bool:
    """True jika versi Streamlit memakai parameter `width="stretch"`."""
    try:
        return "width" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_STRETCH = (
    {"width": "stretch"}
    if _supports_width(st.plotly_chart)
    else {"use_container_width": True}
)
_STRETCH_BTN = (
    {"width": "stretch"}
    if _supports_width(st.download_button)
    else {"use_container_width": True}
)


def show_chart(fig):
    st.plotly_chart(fig, config=PLOTLY_CFG, **_STRETCH)


def download_btn(label, data, file_name, key):
    st.download_button(label=label, data=data, file_name=file_name, mime="text/csv", key=key, **_STRETCH_BTN)


# ==============================================================================
# 2. CLEAN EXECUTIVE BI THEME & CSS
# ==============================================================================
render_html(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Sembunyikan Sidebar, Toggle Button, & Top Toolbar Bawaan Streamlit agar Tidak Terpotong */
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

        /* Global Canvas & Typography */
        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #0F172A !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: #F1F5F9 !important;
        }
        .block-container {
            padding-top: 2rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2.5rem !important;
            padding-right: 2.5rem !important;
            max-width: 1380px !important;
            margin: 0 auto !important;
        }

        /* Executive Top Header */
        .exec-header {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }
        .exec-brand-row {
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }
        .exec-logo {
            width: 44px;
            height: 44px;
            border-radius: 11px;
            background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
            color: #FFFFFF;
            font-weight: 700;
            font-size: 1.05rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 2px 6px rgba(15, 118, 110, 0.25);
        }
        .exec-kicker {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #0F766E;
            margin-bottom: 2px;
        }
        .exec-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.25;
        }
        .exec-subtitle {
            font-size: 0.84rem;
            color: #64748B;
            margin-top: 2px;
        }
        .header-badges {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }
        .meta-badge {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.48rem 0.85rem;
            font-size: 0.8rem;
            color: #475569;
            font-weight: 500;
        }
        .meta-badge strong {
            color: #0F172A;
            font-weight: 600;
        }
        .meta-badge-accent {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            color: #0F766E;
        }
        .meta-badge-accent strong {
            color: #0F766E;
        }

        /* Filter Bar Styling */
        .filter-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.35rem;
        }
        [data-baseweb="select"] > div {
            background-color: #F8FAFC !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            color: #0F172A !important;
            min-height: 38px !important;
        }
        span[data-baseweb="tag"],
        [data-baseweb="tag"] {
            background-color: #E6F4F1 !important;
            color: #0F766E !important;
            border: 1px solid #99F6E4 !important;
            border-radius: 6px !important;
            font-weight: 500 !important;
        }
        span[data-baseweb="tag"] span,
        [data-baseweb="tag"] span {
            color: #0F766E !important;
            font-size: 0.78rem !important;
        }
        span[data-baseweb="tag"] svg,
        [data-baseweb="tag"] svg {
            fill: #0F766E !important;
        }
        [data-baseweb="popover"], ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        li[role="option"] { color: #0F172A !important; }
        li[role="option"]:hover { background-color: #F1F5F9 !important; }

        .inline-stats {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.45rem 0.9rem;
            height: 100%;
        }
        .inline-stat-item {
            text-align: center;
        }
        .inline-stat-num {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .inline-stat-lbl {
            font-size: 0.72rem;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        /* Section Title Divider */
        .section-heading {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin: 1.45rem 0 0.75rem 0;
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.015em;
            margin: 0;
        }
        .section-sub {
            font-size: 0.8rem;
            color: #64748B;
        }

        /* 5 KPI Cards (Simetris & Non-Wrapping) */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-top-ok { border-top: 3.5px solid #059669; }
        .kpi-top-no { border-top: 3.5px solid #DC2626; }
        .kpi-meta-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
            margin-bottom: 0.55rem;
        }
        .kpi-code {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            white-space: nowrap;
        }
        .kpi-name {
            font-size: 0.83rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin-bottom: 0.25rem;
            white-space: nowrap;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-bottom: 0.7rem;
        }
        .kpi-footer {
            border-top: 1px solid #F1F5F9;
            padding-top: 0.5rem;
            font-size: 0.73rem;
            color: #64748B;
        }
        .pill-ok {
            background-color: #ECFDF5;
            color: #065F46;
            border: 1px solid #A7F3D0;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .pill-no {
            background-color: #FEF2F2;
            color: #991B1B;
            border: 1px solid #FECACA;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
        }

        /* Chart & Content Cards */
        .chart-card-header {
            margin-bottom: 0.4rem;
        }
        .chart-title {
            font-size: 0.96rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0;
        }
        .chart-desc {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 2px;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
            padding: 1.15rem 1.3rem !important;
        }

        /* Eval Metric Grid */
        .eval-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.65rem;
            margin-top: 0.5rem;
        }
        .eval-box {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.7rem 0.85rem;
        }
        .eval-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .eval-val {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 2px;
        }

        /* Executive HTML Tables */
        .bi-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.82rem;
            margin-top: 0.35rem;
        }
        .bi-table thead th {
            text-align: left;
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            background-color: #F8FAFC;
            padding: 0.65rem 0.85rem;
            border-top: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
        }
        .bi-table tbody td {
            padding: 0.68rem 0.85rem;
            border-bottom: 1px solid #F1F5F9;
            color: #1E293B;
            vertical-align: middle;
        }
        .bi-table tbody tr:hover { background-color: #F8FAFC; }
        .text-right { text-align: right !important; }
        .font-mono { font-variant-numeric: tabular-nums; font-weight: 600; }

        /* Recommendation Cards */
        .rec-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .rec-tag {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 3px 9px;
            border-radius: 6px;
            margin-bottom: 0.6rem;
        }
        .rec-tag-high { background-color: #FEF2F2; color: #991B1B; }
        .rec-tag-med  { background-color: #FFFBEB; color: #92400E; }
        .rec-tag-opt  { background-color: #ECFDF5; color: #065F46; }
        .rec-title {
            font-size: 0.95rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.5rem 0;
        }
        .rec-body {
            font-size: 0.82rem;
            color: #475569;
            line-height: 1.55;
            margin: 0;
            padding-left: 1.1rem;
        }
        .rec-body li { margin-bottom: 0.35rem; }

        /* Download Button */
        .stDownloadButton button {
            background-color: #0F766E !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            font-size: 0.82rem !important;
            padding: 0.45rem 1rem !important;
        }
        .stDownloadButton button:hover {
            background-color: #115E59 !important;
        }

        /* ---- UX tambahan ---- */
        html { scroll-behavior: smooth; }
        .nav-pills { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0 0 1rem 0; }
        .nav-pills a {
            font-size: 0.8rem; font-weight: 500; color: #334155 !important;
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 999px;
            padding: 0.35rem 0.85rem; text-decoration: none !important;
            transition: all .15s ease;
        }
        .nav-pills a:hover { border-color: #0F766E; color: #0F766E !important; background: #F0FDFA; }
        .kpi-card { transition: transform .15s ease, box-shadow .15s ease; min-height: 178px; }
        .kpi-card:hover { transform: translateY(-2px); box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08); }
        .kpi-info { margin-left: 4px; color: #94A3B8; font-size: 0.75rem; cursor: help; }
        .table-wrap { overflow-x: auto; }
        .bi-table thead th { position: sticky; top: 0; }
        .bi-table tbody tr:nth-child(even) { background-color: #FAFBFD; }
        .empty-state {
            background: #FFFFFF; border: 1px dashed #CBD5E1; border-radius: 14px;
            padding: 2.2rem 1.5rem; text-align: center; margin-top: 1rem;
        }
        .empty-state .es-icon { font-size: 2rem; }
        .empty-state .es-title { font-weight: 700; font-size: 1.05rem; margin: 0.4rem 0 0.2rem 0; }
        .empty-state .es-desc { color: #64748B; font-size: 0.85rem; }
        .app-footer { text-align: center; color: #94A3B8; font-size: 0.75rem; margin-top: 2rem; }
        a:focus-visible, button:focus-visible { outline: 2px solid #0F766E !important; outline-offset: 2px; }

        /* ---- Responsif ---- */
        @media (max-width: 1100px) {
            .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
            [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
            [data-testid="stColumn"], [data-testid="column"] { min-width: calc(50% - 1rem) !important; }
            .exec-title { font-size: 1.2rem; }
        }
        @media (max-width: 640px) {
            [data-testid="stColumn"], [data-testid="column"] { min-width: 100% !important; }
            .kpi-card { min-height: 0; }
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


def status_pill(status: str) -> str:
    if status == "TERCAPAI":
        return '<span class="pill-ok">✓ Tercapai</span>'
    return '<span class="pill-no">✕ Belum Tercapai</span>'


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
# 4. TOP HEADER & INLINE FILTER BAR (TANPA SIDEBAR)
# ==============================================================================
bulan_list = sorted(df_raw["bulan"].unique())
status_batch_list = sorted(df_raw["status_expired"].dropna().unique())

with st.container(border=True):
    f1, f2, f3 = st.columns([2.2, 2.0, 1.8], gap="medium")
    with f1:
        render_html('<div class="filter-label">Filter Periode Bulan</div>', unsafe_allow_html=True)
        selected_bulan = st.multiselect(
            "Periode Bulan",
            options=bulan_list,
            default=bulan_list,
            label_visibility="collapsed",
        )
    with f2:
        render_html('<div class="filter-label">Filter Status Batch Produk</div>', unsafe_allow_html=True)
        selected_batch = st.multiselect(
            "Status Batch",
            options=status_batch_list,
            default=status_batch_list,
            label_visibility="collapsed",
        )
    with f3:
        df_temp = df_raw[
            (df_raw["bulan"].isin(selected_bulan)) & (df_raw["status_expired"].isin(selected_batch))
        ]
        render_html('<div class="filter-label">Cakupan Data Terfilter</div>', unsafe_allow_html=True)
        render_html(
            f"""
            <div class="inline-stats">
                <div class="inline-stat-item">
                    <div class="inline-stat-num">{len(df_temp):,}</div>
                    <div class="inline-stat-lbl">Transaksi</div>
                </div>
                <div class="inline-stat-item">
                    <div class="inline-stat-num">{int(df_temp['jumlah'].sum()) if not df_temp.empty else 0:,}</div>
                    <div class="inline-stat-lbl">Unit Terjual</div>
                </div>
                <div class="inline-stat-item">
                    <div class="inline-stat-num">{df_temp['kode_produk'].nunique() if not df_temp.empty else 0}</div>
                    <div class="inline-stat-lbl">SKU Aktif</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

df = df_raw[
    (df_raw["bulan"].isin(selected_bulan)) & (df_raw["status_expired"].isin(selected_batch))
].copy()

if df.empty:
    render_html(
        """
        <div class="empty-state">
            <div class="es-icon">🔎</div>
            <div class="es-title">Tidak ada data untuk filter ini</div>
            <div class="es-desc">Pilih minimal satu Periode Bulan dan satu Status Batch Produk pada panel filter di atas.</div>
        </div>
        """
    )
    st.stop()


# ==============================================================================
# 5. PERHITUNGAN 5 KPI & MODEL PREDIKTIF (RANDOM FOREST)
# ==============================================================================
# KPI 1: Total Omzet & Laba Kotor
target_omzet = 30_000_000
target_laba = 9_000_000
total_omzet = float(df["total_penjualan"].sum())
total_laba = float(df["laba"].sum())
status_kpi1 = "TERCAPAI" if (total_omzet >= target_omzet and total_laba >= target_laba) else "TIDAK TERCAPAI"

# KPI 2: Margin Laba Bersih (%)
target_margin = 30.00
margin_laba = (total_laba / total_omzet) * 100 if total_omzet > 0 else 0.0
status_kpi2 = "TERCAPAI" if margin_laba >= target_margin else "TIDAK TERCAPAI"

# KPI 3: Kesiapan Stok Top 10 Produk Penyumbang Laba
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

# KPI 5: Proyeksi Pendapatan Mingguan (Random Forest Regressor)
target_mingguan = 2_500_000


@st.cache_data(show_spinner="Melatih model prediksi mingguan…")
def run_forecast(df_all):
    weekly_df = (
        df_all.groupby("minggu_mulai")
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
    return weekly_full, df_pred, mae, rmse, mape, r2


weekly_full, df_pred, mae, rmse, mape, r2 = run_forecast(df_raw)
status_kpi5 = "TERCAPAI" if (df_pred["Prediksi_Pendapatan"] >= target_mingguan).all() else "TIDAK TERCAPAI"
tercapai_count = sum(
    s == "TERCAPAI" for s in [status_kpi1, status_kpi2, status_kpi3, status_kpi4, status_kpi5]
)

tgl_min = df["tanggal"].min().strftime("%d %b %Y")
tgl_max = df["tanggal"].max().strftime("%d %b %Y")


# ==============================================================================
# 6. EXECUTIVE HEADER BANNER (DI ATAS KPI CARDS)
# ==============================================================================
render_html(
    f"""
    <div class="exec-header">
        <div class="exec-brand-row">
            <div class="exec-logo">BI</div>
            <div>
                <div class="exec-kicker">Balanced Scorecard · Data Warehouse & Business Intelligence</div>
                <h1 class="exec-title">Executive Dashboard — Penjualan & Inventori Apotek</h1>
                <div class="exec-subtitle">Evaluasi 5 KPI Perspektif Keuangan, Proses Internal, dan Peramalan Pendapatan (Kelompok 6)</div>
            </div>
        </div>
        <div class="header-badges">
            <div class="meta-badge">Rentang: <strong>{tgl_min} – {tgl_max}</strong></div>
            <div class="meta-badge meta-badge-accent">Capaian KPI: <strong>{tercapai_count} / 5 Tercapai</strong></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)



render_html(
    """
    <div class="nav-pills">
        <a href="#kpi-ringkasan" target="_self">📌 Ringkasan KPI</a>
        <a href="#bagian-1" target="_self">💰 Keuangan &amp; Inventori</a>
        <a href="#bagian-2" target="_self">🤖 Prediksi Mingguan</a>
        <a href="#bagian-3" target="_self">✅ Rekomendasi &amp; Rekap</a>
    </div>
    <div id="kpi-ringkasan"></div>
    """
)

# ==============================================================================
# 7. BARIS 5 KARTU KPI (SIMETRIS & RAPI)
# ==============================================================================
k1, k2, k3, k4, k5 = st.columns(5, gap="medium")

kpi3_sub = (
    f"{top10_menipis.iloc[0]['nama_produk']} (sisa {int(top10_menipis.iloc[0]['stok_akhir'])} unit)"
    if not top10_menipis.empty
    else "Seluruh Top 10 stok aman"
)

cards_data = [
    (
        k1,
        "KPI 1 · Keuangan",
        "Total Omzet & Laba",
        fmt_rp_short(total_omzet),
        f"Laba Kotor: {fmt_rp_short(total_laba)}",
        "Target: Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt",
        status_kpi1,
    ),
    (
        k2,
        "KPI 2 · Keuangan",
        "Margin Laba Bersih",
        f"{margin_laba:.2f}%".replace(".", ","),
        f"{margin_laba - target_margin:+.2f}% dari ambang target".replace(".", ","),
        "Target: ≥ 30,00%",
        status_kpi2,
    ),
    (
        k3,
        "KPI 3 · Proses Internal",
        "Stok Top 10 Produk",
        f"{len(top10_menipis)} Produk",
        kpi3_sub,
        "Target: 0 Produk Stok Menipis",
        status_kpi3,
    ),
    (
        k4,
        "KPI 4 · Proses Internal",
        "Rasio Batch Expired",
        f"{realisasi_expired_pct:.2f}%".replace(".", ","),
        f"Nilai omzet: {fmt_rp(realisasi_expired_rp)}",
        "Target: 0,00% (Zero Expired Sales)",
        status_kpi4,
    ),
    (
        k5,
        "KPI 5 · Prediktif AI",
        "Proyeksi Minggu +1",
        fmt_rp_short(df_pred["Prediksi_Pendapatan"].iloc[0]),
        f"Minggu +2: {fmt_rp_short(df_pred['Prediksi_Pendapatan'].iloc[1])}",
        "Target: ≥ Rp 2,50 Jt / minggu",
        status_kpi5,
    ),
]

KPI_HELP = {
    "KPI 1 · Keuangan": "Total penjualan (omzet) dan laba kotor pada periode & filter terpilih.",
    "KPI 2 · Keuangan": "Laba kotor dibagi omzet, dalam persen. Semakin tinggi semakin sehat.",
    "KPI 3 · Proses Internal": "Jumlah produk Top 10 penyumbang laba yang stoknya sudah menipis.",
    "KPI 4 · Proses Internal": "Porsi omzet dari batch kedaluwarsa. Idealnya 0%.",
    "KPI 5 · Prediktif AI": "Prediksi pendapatan minggu depan memakai Random Forest.",
}

for col, code, name, val, sub, target_txt, stat in cards_data:
    top_cls = "kpi-top-ok" if stat == "TERCAPAI" else "kpi-top-no"
    with col:
        render_html(
            f"""
            <div class="kpi-card {top_cls}">
                <div>
                    <div class="kpi-meta-row">
                        <span class="kpi-code">{code}</span>
                        {status_pill(stat)}
                    </div>
                    <div class="kpi-name" title="{KPI_HELP[code]}">{name}<span class="kpi-info">ⓘ</span></div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                <div class="kpi-footer">{target_txt}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 8. BAGIAN 1: ANALISIS KEUANGAN & PROSES INTERNAL (GRID 2x2)
# ==============================================================================
render_html(
    """
    <div class="section-heading" id="bagian-1">
        <h2 class="section-title">1. Kinerja Keuangan & Kesiapan Inventori (KPI 1 – KPI 4)</h2>
        <span class="section-sub">Visualisasi deskriptif profitabilitas bulanan, stok produk unggulan, dan kualitas batch</span>
    </div>
    """,
    unsafe_allow_html=True,
)

BASE_LAYOUT = dict(
    separators=",.",  # format angka Indonesia: 1.234.567,89
    font=dict(family="Inter, sans-serif", color="#334155", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
)

monthly_kpi = df.groupby("bulan")[["total_penjualan", "laba"]].sum().reset_index()
monthly_kpi["margin_pct"] = (monthly_kpi["laba"] / monthly_kpi["total_penjualan"]) * 100

r1_c1, r1_c2 = st.columns(2, gap="medium")

with r1_c1:
    with st.container(border=True):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Tren Omzet & Laba Kotor Bulanan (KPI 1)</div>
                <div class="chart-desc">Perbandingan total pendapatan penjualan dan laba kotor operasional per periode</div>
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
                marker_color="#0F766E",
                hovertemplate="<b>%{x}</b><br>Omzet: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan"],
                y=monthly_kpi["laba"],
                name="Laba Kotor",
                marker_color="#38BDF8",
                hovertemplate="<b>%{x}</b><br>Laba: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.update_layout(
            **BASE_LAYOUT,
            barmode="group",
            bargap=0.3,
            bargroupgap=0.08,
            height=300,
            margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
        )
        show_chart(fig1)

with r1_c2:
    with st.container(border=True):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Konsistensi Margin Laba Bersih % (KPI 2)</div>
                <div class="chart-desc">Realisasi rasio profitabilitas tiap bulan terhadap ambang batas target 30,00%</div>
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
                textfont=dict(size=11, color="#0F172A"),
                line=dict(color="#2563EB", width=3),
                marker=dict(size=8, color="#FFFFFF", line=dict(color="#2563EB", width=2.5)),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)",
                hovertemplate="<b>%{x}</b><br>Margin: %{y:.2f}%<extra></extra>",
            )
        )
        fig2.add_hline(
            y=target_margin,
            line_dash="dash",
            line_color="#DC2626",
            line_width=1.5,
            annotation_text="Target 30%",
            annotation_position="bottom right",
            annotation_font_color="#DC2626",
        )
        y_top = max(float(monthly_kpi["margin_pct"].max()) + 10, 42)
        fig2.update_layout(
            **BASE_LAYOUT,
            height=300,
            margin=dict(l=10, r=10, t=35, b=10),
            showlegend=False,
            xaxis=dict(showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, ticksuffix="%", range=[0, y_top]),
        )
        show_chart(fig2)

render_html("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
r2_c1, r2_c2 = st.columns([1.45, 1], gap="medium")

with r2_c1:
    with st.container(border=True):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Top 10 Produk Penyumbang Laba & Kesiapan Stok (KPI 3)</div>
                <div class="chart-desc">Pemetaan kontributor laba utama untuk mendeteksi risiko kekosongan stok (stok menipis)</div>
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
            color_discrete_map={"Aman": "#0F766E", "Stok Menipis": "#E11D48"},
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
            height=345,
            margin=dict(l=10, r=15, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
            yaxis=dict(showgrid=False, title=None),
        )
        show_chart(fig3)

with r2_c2:
    with st.container(border=True):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Komposisi Omzet per Status Batch (KPI 4)</div>
                <div class="chart-desc">Proporsi penjualan produk aktif, non-batch, dan batch kedaluwarsa</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig4 = px.pie(
            kpi_batch,
            values="total_omzet",
            names="status_expired",
            hole=0.62,
            color="status_expired",
            color_discrete_map={"Aktif": "#059669", "Non-Batch": "#0284C7", "Expired": "#E11D48"},
        )
        fig4.update_traces(
            textposition="outside",
            textinfo="percent",
            hovertemplate="<b>%{label}</b><br>Omzet: Rp %{value:,.0f}<br>Proporsi: %{percent}<extra></extra>",
        )
        fig4.update_layout(
            **BASE_LAYOUT,
            height=345,
            margin=dict(l=10, r=10, t=25, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5, title=None),
            annotations=[
                dict(
                    text=f"<b>{fmt_rp_short(total_omzet)}</b><br><span style='font-size:11px;color:#64748B'>Total Omzet</span>",
                    x=0.5,
                    y=0.5,
                    font_size=14,
                    showarrow=False,
                )
            ],
        )
        show_chart(fig4)


# ==============================================================================
# 9. BAGIAN 2: PERAMALAN PENDAPATAN MINGGUAN — RANDOM FOREST (KPI 5)
# ==============================================================================
render_html(
    """
    <div class="section-heading" id="bagian-2">
        <h2 class="section-title">2. Proyeksi Pendapatan Mingguan — Random Forest Regressor (KPI 5)</h2>
        <span class="section-sub">Model prediktif deret waktu berbasis fitur lag mingguan dan evaluasi akurasi holdout</span>
    </div>
    """,
    unsafe_allow_html=True,
)

p_left, p_right = st.columns([1.45, 1], gap="medium")

with p_left:
    with st.container(border=True):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Tren Pendapatan Aktual & Proyeksi 2 Minggu Ke Depan (W+1 & W+2)</div>
                <div class="chart-desc">Agregasi minggu penuh (≥ 5 hari transaksi aktif) dibandingkan dengan target Rp 2,50 Jt/minggu</div>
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
                line=dict(color="#0F766E", width=2.8),
                marker=dict(size=7, color="#0F766E"),
                hovertemplate="<b>Minggu %{x|%d %b %Y}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig5.add_trace(
            go.Scatter(
                x=[weekly_full["minggu_mulai"].iloc[-1]] + list(df_pred["Awal_Minggu"]),
                y=[weekly_full["total_pendapatan"].iloc[-1]] + list(df_pred["Prediksi_Pendapatan"]),
                mode="lines+markers",
                name="Proyeksi W+1 & W+2",
                line=dict(color="#2563EB", width=2.8, dash="dash"),
                marker=dict(symbol="diamond", size=9, color="#2563EB"),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Proyeksi: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig5.add_hline(
            y=target_mingguan,
            line_dash="dot",
            line_color="#059669",
            line_width=1.6,
            annotation_text="Target Rp 2,5 Jt/minggu",
            annotation_position="bottom right",
            annotation_font_color="#059669",
        )
        fig5.update_layout(
            **BASE_LAYOUT,
            height=355,
            margin=dict(l=10, r=15, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
        )
        show_chart(fig5)

with p_right:
    with st.container(border=True):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Hasil Proyeksi & Evaluasi Model</div>
                <div class="chart-desc">Target mingguan Rp 2.500.000 & pengujian 3 minggu terakhir</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pred_rows_html = ""
        for _, row in df_pred.iterrows():
            pred_rows_html += (
                f"<tr>"
                f"<td><strong>{row['Horizon']}</strong><br><span style='font-size:0.73rem;color:#64748B'>{row['Periode']}</span></td>"
                f"<td class='text-right font-mono'>{fmt_rp(row['Prediksi_Pendapatan'])}</td>"
                f"<td class='text-right'>{status_pill(row['Status'])}</td>"
                f"</tr>"
            )
        render_html(
            f"""
            <div class="table-wrap"><table class="bi-table">
                <thead><tr><th>Periode</th><th class="text-right">Prediksi</th><th class="text-right">Status</th></tr></thead>
                <tbody>{pred_rows_html}</tbody>
            </table></div>
            <div class="eval-grid" style="margin-top:0.9rem;">
                <div class="eval-box"><div class="eval-label">MAE (Mean Abs Error)</div><div class="eval-val">{fmt_rp(mae)}</div></div>
                <div class="eval-box"><div class="eval-label">RMSE</div><div class="eval-val">{fmt_rp(rmse)}</div></div>
                <div class="eval-box"><div class="eval-label">MAPE</div><div class="eval-val">{mape:.2f}%</div></div>
                <div class="eval-box"><div class="eval-label">R² Score</div><div class="eval-val">{r2:.4f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==============================================================================
# 10. BAGIAN 3: REKOMENDASI EKSEKUTIF & REKAPITULASI 5 KPI
# ==============================================================================
render_html(
    """
    <div class="section-heading" id="bagian-3">
        <h2 class="section-title">3. Rekomendasi Strategis & Rekapitulasi Evaluasi KPI</h2>
        <span class="section-sub">Rencana tindak lanjut operasional dan ringkasan status Balanced Scorecard</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not top10_menipis.empty:
    top_risk = top10_menipis.iloc[0]
    rec1_item = (
        f"Segera lakukan <i>reorder</i> prioritas untuk <strong>{top_risk['nama_produk']}</strong> "
        f"(penyumbang laba {fmt_rp(top_risk['total_laba'])}, sisa stok {int(top_risk['stok_akhir'])} unit di <i>{top_risk['lokasi_rak']}</i>)."
    )
else:
    rec1_item = "Seluruh Top 10 produk penyumbang laba pada filter aktif saat ini berada pada status stok <strong>Aman</strong>."

rec1, rec2, rec3 = st.columns(3, gap="medium")
with rec1:
    render_html(
        f"""
        <div class="rec-card">
            <span class="rec-tag rec-tag-high">Prioritas Tinggi · KPI 3</span>
            <div class="rec-title">Restock Prioritas Produk Laba Tertinggi</div>
            <ul class="rec-body">
                <li>{rec1_item}</li>
                <li>Aktifkan notifikasi otomatis (<i>reorder point alert</i>) saat <code>stok_akhir &le; stok_minimum</code> untuk mencegah <i>lost sales</i>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with rec2:
    render_html(
        f"""
        <div class="rec-card">
            <span class="rec-tag rec-tag-med">Audit Operasional · KPI 4</span>
            <div class="rec-title">Eliminasi Penjualan Batch Expired (FEFO)</div>
            <ul class="rec-body">
                <li>Tercatat <strong>{realisasi_expired_pct:.2f}% omzet ({fmt_rp(realisasi_expired_rp)})</strong> berasal dari batch berstatus <i>Expired</i>.</li>
                <li>Terapkan rotasi <strong>FEFO (First Expired, First Out)</strong> dengan peringatan dini 90 hari sebelum kedaluwarsa serta blokir transaksi POS otomatis.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with rec3:
    render_html(
        f"""
        <div class="rec-card">
            <span class="rec-tag rec-tag-opt">Pertumbuhan · KPI 1, 2 & 5</span>
            <div class="rec-title">Optimalisasi Kas & Pengadaan Mingguan</div>
            <ul class="rec-body">
                <li>Margin laba tercatat sehat di <strong>{margin_laba:.2f}%</strong> dengan proyeksi pendapatan <strong>{fmt_rp_short(df_pred['Prediksi_Pendapatan'].min())} – {fmt_rp_short(df_pred['Prediksi_Pendapatan'].max())}/minggu</strong>.</li>
                <li>Alokasikan anggaran pengadaan mingguan secara proporsional pada produk <i>fast-moving</i> bermargin tinggi.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_html("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

ringkasan_kpi = pd.DataFrame(
    [
        {"Kode": "KPI 1", "Perspektif BSC": "Keuangan", "Indikator": "Total Omzet & Laba Kotor", "Target": "Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt", "Realisasi": f"Omzet {fmt_rp(total_omzet)} | Laba {fmt_rp(total_laba)}", "Status": status_kpi1},
        {"Kode": "KPI 2", "Perspektif BSC": "Keuangan", "Indikator": "Margin Laba Bersih (%)", "Target": "≥ 30,00%", "Realisasi": f"{margin_laba:.2f}%".replace(".", ","), "Status": status_kpi2},
        {"Kode": "KPI 3", "Perspektif BSC": "Proses Internal", "Indikator": "Kesiapan Stok Top 10 Produk", "Target": "0 Produk Top 10 Stok Menipis", "Realisasi": f"{len(top10_menipis)} Produk Top 10 Stok Menipis", "Status": status_kpi3},
        {"Kode": "KPI 4", "Perspektif BSC": "Proses Internal", "Indikator": "Rasio Penjualan Batch Expired", "Target": "0,00% (Zero Expired Sales)", "Realisasi": f"{realisasi_expired_pct:.2f}% ({fmt_rp(realisasi_expired_rp)})".replace(".", ",", 1), "Status": status_kpi4},
        {"Kode": "KPI 5", "Perspektif BSC": "Keuangan (Prediktif)", "Indikator": "Proyeksi Pendapatan Mingguan", "Target": "≥ Rp 2.500.000 / minggu", "Realisasi": f"W+1: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[0])} | W+2: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Status": status_kpi5},
    ]
)

with st.container(border=True):
    h_left, h_right, h_right2 = st.columns([3, 1, 1])
    with h_left:
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title">Tabel Rekapitulasi Evaluasi 5 KPI Balanced Scorecard</div>
                <div class="chart-desc">Ringkasan capaian aktual terhadap target strategis untuk pelaporan eksekutif</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        download_btn(
            "Unduh Rekap KPI (.csv)",
            ringkasan_kpi.to_csv(index=False).encode("utf-8"),
            "rekapitulasi_5_kpi_apotek.csv",
            key="dl_rekap",
        )
    with h_right2:
        download_btn(
            "Unduh Data Terfilter (.csv)",
            df.drop(columns=["minggu_mulai"], errors="ignore").to_csv(index=False).encode("utf-8"),
            "data_penjualan_terfilter.csv",
            key="dl_data",
        )

    kpi_rows_html = ""
    for _, row in ringkasan_kpi.iterrows():
        kpi_rows_html += (
            f"<tr>"
            f"<td><strong>{row['Kode']}</strong></td>"
            f"<td>{row['Perspektif BSC']}</td>"
            f"<td>{row['Indikator']}</td>"
            f"<td>{row['Target']}</td>"
            f"<td class='font-mono'>{row['Realisasi']}</td>"
            f"<td class='text-right'>{status_pill(row['Status'])}</td>"
            f"</tr>"
        )
    render_html(
        f"""
        <div class="table-wrap"><table class="bi-table">
            <thead>
                <tr>
                    <th>Kode</th>
                    <th>Perspektif BSC</th>
                    <th>Indikator Kinerja</th>
                    <th>Target</th>
                    <th>Realisasi</th>
                    <th class="text-right">Status</th>
                </tr>
            </thead>
            <tbody>{kpi_rows_html}</tbody>
        </table></div>
        """,
        unsafe_allow_html=True,
    )


render_html(
    f"""
    <div class="app-footer">
        Executive Dashboard DWBI · Apotek · Kelompok 6 — data {tgl_min} s.d. {tgl_max}
    </div>
    """
)
