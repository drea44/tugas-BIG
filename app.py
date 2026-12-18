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
    page_title="Dashboard Penjualan & Inventori Apotek",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PLOTLY_CFG = {"displayModeBar": False}


def render_html(body: str):
    """Render blok HTML tanpa memicu code block Markdown akibat indentasi."""
    compact = "\n".join(line.strip() for line in body.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


# ==============================================================================
# 2. CLEAN EDITORIAL BI THEME (ZERO AI-SLOP, FORCE LIGHT MODE)
# ==============================================================================
render_html(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            color-scheme: light !important;
        }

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

        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            background-color: #F4F5F7 !important;
            color: #111827 !important;
            -webkit-font-smoothing: antialiased;
        }

        .block-container {
            padding-top: 2.25rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 2.5rem !important;
            padding-right: 2.5rem !important;
            max-width: 1320px !important;
            margin: 0 auto !important;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03) !important;
            padding: 1.15rem 1.3rem !important;
            box-sizing: border-box !important;
            max-width: 100% !important;
            width: 100% !important;
            overflow: visible !important;
        }
        [data-testid="stVerticalBlock"] {
            max-width: 100% !important;
            box-sizing: border-box !important;
        }

        /* Cegah grafik terpotong di bawah / kanan / kiri */
        [data-testid="stPlotlyChart"],
        .stPlotlyChart,
        .js-plotly-plot,
        .plot-container,
        .svg-container {
            overflow: visible !important;
        }

        .page-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            flex-wrap: wrap;
            gap: 1rem;
            padding-bottom: 1.1rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid #E5E7EB;
        }
        .page-eyebrow {
            font-size: 0.73rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #6B7280;
            margin-bottom: 0.25rem;
        }
        .page-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #111827;
            letter-spacing: -0.025em;
            line-height: 1.2;
            margin: 0;
        }
        .page-meta {
            font-size: 0.82rem;
            color: #4B5563;
            margin-top: 0.35rem;
            font-variant-numeric: tabular-nums;
        }
        .page-meta .sep {
            color: #D1D5DB;
            margin: 0 0.45rem;
        }

        .score-box {
            display: inline-flex;
            align-items: center;
            gap: 0.6rem;
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.48rem 0.85rem;
            font-size: 0.81rem;
            color: #374151;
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

        .filter-label {
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #6B7280;
            margin-bottom: 0.35rem;
        }
        .stApp [data-testid="stMultiSelect"] label {
            display: none !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
            background-color: #F9FAFB !important;
            border: 1px solid #D1D5DB !important;
            border-radius: 7px !important;
            color: #111827 !important;
            min-height: 38px !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] input {
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] {
            background-color: #ECFDF5 !important;
            border: 1px solid #A7F3D0 !important;
            border-radius: 5px !important;
            color: #065F46 !important;
            height: 24px !important;
            margin: 2px 4px 2px 0 !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] span {
            color: #065F46 !important;
            font-size: 0.76rem !important;
            font-weight: 500 !important;
        }
        .stApp [data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
        .stApp [data-testid="stMultiSelect"] [data-baseweb="select"] svg {
            fill: #047857 !important;
            color: #047857 !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E5E7EB !important;
            border-radius: 8px !important;
            box-shadow: 0 8px 20px rgba(17, 24, 39, 0.08) !important;
        }
        div[data-baseweb="popover"] li[role="option"] {
            color: #111827 !important;
            font-size: 0.83rem !important;
        }
        div[data-baseweb="popover"] li[role="option"]:hover {
            background-color: #F3F4F6 !important;
        }

        .stDownloadButton button {
            background-color: #111827 !important;
            color: #FFFFFF !important;
            border: 1px solid #111827 !important;
            border-radius: 7px !important;
            font-weight: 500 !important;
            font-size: 0.8rem !important;
            height: 38px !important;
            padding: 0 0.95rem !important;
        }
        .stDownloadButton button:hover {
            background-color: #1F2937 !important;
            border-color: #1F2937 !important;
        }
        .stDownloadButton button p {
            color: #FFFFFF !important;
            font-size: 0.8rem !important;
            margin: 0 !important;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.9rem;
            margin-top: 1.15rem;
            margin-bottom: 1.5rem;
            align-items: stretch;
        }
        @media (max-width: 1120px) {
            .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        }
        @media (max-width: 720px) {
            .kpi-grid { grid-template-columns: 1fr; }
        }
        .kpi-item {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 8px;
            margin-bottom: 0.75rem;
        }
        .kpi-code {
            font-size: 0.72rem;
            font-weight: 700;
            color: #111827;
            letter-spacing: 0.03em;
        }
        .kpi-persp {
            font-size: 0.72rem;
            color: #6B7280;
            margin-top: 1px;
        }
        .kpi-name {
            font-size: 0.82rem;
            font-weight: 500;
            color: #374151;
            margin-bottom: 0.25rem;
        }
        .kpi-val {
            font-size: 1.58rem;
            font-weight: 700;
            color: #111827;
            letter-spacing: -0.025em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.3rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #4B5563;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.85rem;
        }
        .kpi-foot {
            border-top: 1px solid #F3F4F6;
            padding-top: 0.55rem;
            font-size: 0.72rem;
            color: #6B7280;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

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

        .sec-bar {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 1.65rem 0 0.75rem 0;
        }
        .sec-title {
            font-size: 1rem;
            font-weight: 700;
            color: #111827;
            letter-spacing: -0.015em;
        }
        .sec-desc {
            font-size: 0.78rem;
            color: #6B7280;
        }

        .card-head {
            margin-bottom: 0.4rem;
        }
        .card-title {
            font-size: 0.93rem;
            font-weight: 600;
            color: #111827;
            letter-spacing: -0.01em;
        }
        .card-sub {
            font-size: 0.76rem;
            color: #6B7280;
            margin-top: 2px;
        }
        .chart-note {
            font-size: 0.78rem;
            color: #4B5563;
            line-height: 1.5;
            margin-top: 0.55rem;
            padding-top: 0.6rem;
            border-top: 1px dashed #E5E7EB;
        }

        .donut-legend {
            display: flex;
            flex-direction: column;
            gap: 4px;
            margin-top: 0.35rem;
        }
        .dl-row {
            display: grid;
            grid-template-columns: 12px 1fr auto 74px;
            align-items: center;
            gap: 0.6rem;
            padding: 0.45rem 0.65rem;
            border-radius: 7px;
            font-size: 0.81rem;
        }
        .dl-row:nth-child(odd) { background-color: #F9FAFB; }
        .dl-dot { width: 9px; height: 9px; border-radius: 2px; }
        .dl-name { font-weight: 600; color: #111827; }
        .dl-val { color: #4B5563; font-variant-numeric: tabular-nums; }
        .dl-pct { text-align: right; font-weight: 700; color: #111827; font-variant-numeric: tabular-nums; }
        .dl-warn .dl-pct { color: #B91C1C; }

        .eval-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.6rem;
            margin-top: 0.85rem;
        }
        .eval-cell {
            background-color: #F9FAFB;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
        }
        .eval-lbl {
            font-size: 0.68rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #6B7280;
        }
        .eval-num {
            font-size: 1.02rem;
            font-weight: 700;
            color: #111827;
            font-variant-numeric: tabular-nums;
            margin-top: 2px;
        }

        .note {
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            font-size: 0.78rem;
            line-height: 1.5;
            margin-top: 0.75rem;
            box-sizing: border-box !important;
            max-width: 100% !important;
            width: auto !important;
            overflow-wrap: break-word !important;
            word-break: break-word !important;
        }
        .note-warn {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
        }
        .note-info {
            background-color: #F9FAFB;
            border: 1px solid #E5E7EB;
            color: #374151;
        }

        .table-wrap { overflow-x: auto; }
        .bi-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.82rem;
            margin-top: 0.35rem;
        }
        .bi-table thead th {
            text-align: left;
            font-size: 0.69rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #6B7280;
            background-color: #F9FAFB;
            padding: 0.62rem 0.8rem;
            border-top: 1px solid #E5E7EB;
            border-bottom: 1px solid #E5E7EB;
        }
        .bi-table tbody td {
            padding: 0.65rem 0.8rem;
            border-bottom: 1px solid #F3F4F6;
            color: #1F2937;
            vertical-align: middle;
        }
        .bi-table tbody tr:last-child td { border-bottom: none; }
        .bi-table tbody tr:hover { background-color: #F9FAFB; }
        .text-right { text-align: right !important; }
        .font-mono { font-variant-numeric: tabular-nums; font-weight: 600; }

        .rec-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1rem;
            align-items: stretch;
        }
        @media (max-width: 960px) {
            .rec-grid { grid-template-columns: 1fr; }
        }
        .rec-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 10px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.03);
        }
        .ac-high { border-left: 3px solid #DC2626; }
        .ac-med  { border-left: 3px solid #D97706; }
        .ac-ok   { border-left: 3px solid #059669; }
        .rec-kicker {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #6B7280;
            margin-bottom: 0.35rem;
        }
        .rec-title {
            font-size: 0.92rem;
            font-weight: 700;
            color: #111827;
            margin-bottom: 0.45rem;
        }
        .rec-body {
            font-size: 0.81rem;
            color: #4B5563;
            line-height: 1.55;
            margin: 0;
            padding-left: 1.1rem;
        }
        .rec-body li { margin-bottom: 0.35rem; }
        .rec-body code {
            background-color: #F3F4F6;
            color: #111827;
            border-radius: 4px;
            padding: 1px 5px;
            font-size: 0.77rem;
        }

        .app-footer {
            text-align: center;
            color: #6B7280;
            font-size: 0.75rem;
            margin-top: 2rem;
        }
    </style>
    """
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


def fmt_jt(v: float) -> str:
    if abs(v) >= 1_000_000:
        return f"{v / 1e6:.1f}".replace(".", ",") + " Jt"
    if abs(v) >= 1_000:
        return f"{v / 1e3:.0f} Rb"
    return f"{v:.0f}"


def fmt_dec(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def fmt_pct(v: float, d: int = 2) -> str:
    return f"{fmt_dec(v, d)}%"


def status_dot(status: str) -> str:
    if status == "TERCAPAI":
        return '<span class="st-ind st-ok">Tercapai</span>'
    return '<span class="st-ind st-no">Belum Tercapai</span>'


def show_chart(fig: go.Figure, height: int = 320, top_margin: int = 44, bottom_margin: int = 42, left_margin: int = 16, right_margin: int = 24):
    fig.update_layout(
        separators=",.",
        font=dict(family="Inter, sans-serif", color="#374151", size=11.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#111827", font_color="#FFFFFF", font_size=12, bordercolor="#111827"),
        height=height,
        margin=dict(l=left_margin, r=right_margin, t=top_margin, b=bottom_margin),
    )
    fig.update_xaxes(
        tickfont=dict(color="#4B5563", size=11),
        linecolor="#E5E7EB",
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        tickfont=dict(color="#4B5563", size=11),
        zeroline=False,
        automargin=True,
    )
    st.plotly_chart(fig, theme=None, config=PLOTLY_CFG, use_container_width=True)


def rupiah_axis(max_val: float, n_ticks: int = 4, pad: float = 1.18) -> dict:
    if not max_val or max_val <= 0:
        return {}
    raw = max_val / n_ticks
    mag = 10 ** np.floor(np.log10(raw))
    step = next((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), raw)
    top = int(np.ceil(max_val / step))
    vals = [i * step for i in range(top + 1)]

    def lab(v):
        if v == 0:
            return "Rp 0"
        if step >= 1_000_000:
            return "Rp " + f"{v / 1e6:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " Jt"
        return "Rp " + f"{v / 1e3:.0f}" + " Rb"

    upper = max(vals[-1] * 1.06, max_val * pad)
    return dict(
        tickmode="array",
        tickvals=vals,
        ticktext=[lab(v) for v in vals],
        tickprefix="",
        range=[0, upper],
    )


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
# 4. HEADER & PANEL FILTER
# ==============================================================================
header_slot = st.empty()

bulan_list = sorted(df_raw["bulan"].unique())
status_batch_list = sorted(df_raw["status_expired"].dropna().unique())

with st.container(border=True):
    f1, f2, f3 = st.columns([2.2, 2.0, 1.1], gap="medium", vertical_alignment="bottom")
    with f1:
        render_html('<div class="filter-label">Periode Bulan</div>')
        selected_bulan = st.multiselect(
            "Periode Bulan",
            options=bulan_list,
            default=bulan_list,
            label_visibility="collapsed",
        )
    with f2:
        render_html('<div class="filter-label">Status Batch Produk</div>')
        selected_batch = st.multiselect(
            "Status Batch",
            options=status_batch_list,
            default=status_batch_list,
            label_visibility="collapsed",
        )
    with f3:
        export_slot = st.empty()

df = df_raw[
    (df_raw["bulan"].isin(selected_bulan)) & (df_raw["status_expired"].isin(selected_batch))
].copy()

if df.empty:
    header_slot.markdown(
        """
        <div class="page-header">
            <div>
                <div class="page-eyebrow">Balanced Scorecard · DWBI Apotek · Kelompok 6</div>
                <div class="page-title">Kinerja Penjualan & Inventori Apotek</div>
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
target_omzet = 30_000_000
target_laba = 9_000_000
total_omzet = float(df["total_penjualan"].sum())
total_laba = float(df["laba"].sum())
status_kpi1 = "TERCAPAI" if (total_omzet >= target_omzet and total_laba >= target_laba) else "TIDAK TERCAPAI"

target_margin = 30.00
margin_laba = (total_laba / total_omzet) * 100 if total_omzet > 0 else 0.0
status_kpi2 = "TERCAPAI" if margin_laba >= target_margin else "TIDAK TERCAPAI"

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

target_mingguan = 2_500_000


@st.cache_data(show_spinner="Menghitung proyeksi pendapatan mingguan...")
def run_forecast(df_all: pd.DataFrame):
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

    return weekly_full, pd.DataFrame(prediksi_list), mae, rmse, mape, r2, weekly_df


weekly_full, df_pred, mae, rmse, mape, r2, weekly_all = run_forecast(df_raw)
status_kpi5 = "TERCAPAI" if (df_pred["Prediksi_Pendapatan"] >= target_mingguan).all() else "TIDAK TERCAPAI"
all_statuses = [status_kpi1, status_kpi2, status_kpi3, status_kpi4, status_kpi5]
tercapai_count = sum(s == "TERCAPAI" for s in all_statuses)

ringkasan_kpi = pd.DataFrame(
    [
        {"Kode": "KPI 1", "Perspektif BSC": "Keuangan", "Indikator": "Total Omzet & Laba Kotor", "Target": "Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt", "Realisasi": f"Omzet {fmt_rp(total_omzet)} | Laba {fmt_rp(total_laba)}", "Status": status_kpi1},
        {"Kode": "KPI 2", "Perspektif BSC": "Keuangan", "Indikator": "Margin Laba Bersih (%)", "Target": "≥ 30,00%", "Realisasi": fmt_pct(margin_laba), "Status": status_kpi2},
        {"Kode": "KPI 3", "Perspektif BSC": "Proses Internal", "Indikator": "Kesiapan Stok Top 10 Produk", "Target": "0 Produk Top 10 Stok Menipis", "Realisasi": f"{len(top10_menipis)} Produk Top 10 Stok Menipis", "Status": status_kpi3},
        {"Kode": "KPI 4", "Perspektif BSC": "Proses Internal", "Indikator": "Rasio Penjualan Batch Expired", "Target": "0,00% (Zero Expired Sales)", "Realisasi": f"{fmt_pct(realisasi_expired_pct)} ({fmt_rp(realisasi_expired_rp)})", "Status": status_kpi4},
        {"Kode": "KPI 5", "Perspektif BSC": "Keuangan (Prediktif)", "Indikator": "Proyeksi Pendapatan Mingguan", "Target": "≥ Rp 2.500.000 / minggu", "Realisasi": f"W+1: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[0])} | W+2: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Status": status_kpi5},
    ]
)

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
            <div class="page-eyebrow">Balanced Scorecard · DWBI Apotek · Kelompok 6</div>
            <div class="page-title">Kinerja Penjualan & Inventori Apotek</div>
            <div class="page-meta">
                {tgl_min} – {tgl_max}
                <span class="sep">•</span>{len(df):,} transaksi
                <span class="sep">•</span>{int(df['jumlah'].sum()):,} unit terjual
                <span class="sep">•</span>{df['kode_produk'].nunique()} SKU aktif
            </div>
        </div>
        <div class="score-box">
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
# 6. BARIS 5 KARTU KPI
# ==============================================================================
kpi3_sub = (
    f"{top10_menipis.iloc[0]['nama_produk']} · sisa {int(top10_menipis.iloc[0]['stok_akhir'])} unit"
    if not top10_menipis.empty
    else "Seluruh Top 10 aman"
)
delta_margin = margin_laba - target_margin
delta_margin_txt = (
    f"+{fmt_dec(delta_margin, 2)} poin vs target"
    if delta_margin >= 0
    else f"−{fmt_dec(abs(delta_margin), 2)} poin vs target"
)

cards_data = [
    ("KPI 1", "Keuangan", "Total Omzet & Laba", fmt_rp_short(total_omzet),
     f"Laba kotor {fmt_rp_short(total_laba)}", "Target ≥ Rp 30 Jt · Laba ≥ Rp 9 Jt", status_kpi1),
    ("KPI 2", "Keuangan", "Margin Laba Bersih", fmt_pct(margin_laba),
     delta_margin_txt, "Target ≥ 30,00%", status_kpi2),
    ("KPI 3", "Proses Internal", "Stok Top 10 Produk", f"{len(top10_menipis)} Produk",
     kpi3_sub, "Target 0 produk menipis", status_kpi3),
    ("KPI 4", "Proses Internal", "Rasio Batch Expired", fmt_pct(realisasi_expired_pct),
     f"Nilai {fmt_rp(realisasi_expired_rp)}", "Target 0,00% penjualan expired", status_kpi4),
    ("KPI 5", "Prediktif AI", "Proyeksi Minggu +1", fmt_rp_short(df_pred["Prediksi_Pendapatan"].iloc[0]),
     f"W+2: {fmt_rp_short(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Target ≥ Rp 2,50 Jt / minggu", status_kpi5),
]

kpi_html_items = ""
for code, persp, name, val, sub, foot, stat in cards_data:
    kpi_html_items += (
        f'<div class="kpi-item">'
        f'<div><div class="kpi-top"><div><div class="kpi-code">{code}</div>'
        f'<div class="kpi-persp">{persp}</div></div>{status_dot(stat)}</div>'
        f'<div class="kpi-name">{name}</div>'
        f'<div class="kpi-val">{val}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
        f'<div class="kpi-foot">{foot}</div>'
        f"</div>"
    )
render_html(f'<div class="kpi-grid">{kpi_html_items}</div>')


# ==============================================================================
# 7. BAGIAN 1: KINERJA KEUANGAN & INVENTORI (GRID 2x2)
# ==============================================================================
render_html(
    """
    <div class="sec-bar">
        <div class="sec-title">1. Kinerja Keuangan & Kesiapan Inventori</div>
        <div class="sec-desc">KPI 1 – KPI 4 · Profitabilitas bulanan, stok kontributor laba, dan kualitas batch</div>
    </div>
    """
)

BULAN_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}
_last_day_by_month = df_raw.groupby("bulan")["tanggal"].max()


def month_is_partial(b: str) -> bool:
    return _last_day_by_month[b].date() < pd.Period(b).end_time.date()


def label_bulan(b: str) -> str:
    y, m = b.split("-")
    return f"{BULAN_ID[int(m)]} {y}" + ("*" if month_is_partial(b) else "")


monthly_kpi = df.groupby("bulan")[["total_penjualan", "laba"]].sum().reset_index()
monthly_kpi["margin_pct"] = (monthly_kpi["laba"] / monthly_kpi["total_penjualan"]) * 100
monthly_kpi["bulan_label"] = monthly_kpi["bulan"].apply(label_bulan)

partial_notes = [
    f"<strong>{label_bulan(b).rstrip('*')}</strong> tercatat sampai {_last_day_by_month[b].strftime('%d %b %Y')}"
    for b in monthly_kpi["bulan"] if month_is_partial(b)
]
partial_txt = (
    " Catatan (*): " + "; ".join(partial_notes) + " (belum satu bulan penuh)."
    if partial_notes else ""
)

r1_c1, r1_c2 = st.columns(2, gap="medium")

# Gambar 1: Total Omzet diganti menjadi hijau (#059669), Laba Kotor tetap biru (#2563EB)
with r1_c1:
    with st.container(border=True):
        render_html(
            """
            <div class="card-head">
                <div class="card-title">Tren Omzet & Laba Kotor Bulanan (KPI 1)</div>
                <div class="card-sub">Perbandingan pendapatan penjualan dan laba kotor per periode</div>
            </div>
            """
        )
        fig1 = go.Figure()
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan_label"],
                y=monthly_kpi["total_penjualan"],
                name="Total Omzet",
                marker_color="#059669",
                marker_line_width=0,
                text=[fmt_jt(v) for v in monthly_kpi["total_penjualan"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color="#047857"),
                hovertemplate="<b>%{x}</b><br>Omzet: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan_label"],
                y=monthly_kpi["laba"],
                name="Laba Kotor",
                marker_color="#2563EB",
                marker_line_width=0,
                text=[fmt_jt(v) for v in monthly_kpi["laba"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=10.5, color="#1D4ED8"),
                hovertemplate="<b>%{x}</b><br>Laba: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.update_layout(
            barmode="group",
            bargap=0.32,
            bargroupgap=0.08,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(type="category", showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6", title=None, **rupiah_axis(float(monthly_kpi[["total_penjualan", "laba"]].max().max()), pad=1.24)),
        )
        show_chart(fig1, height=325, top_margin=46, bottom_margin=48, left_margin=16, right_margin=20)
        best_m = monthly_kpi.loc[monthly_kpi["total_penjualan"].idxmax()]
        render_html(
            f'<div class="chart-note">Omzet tertinggi: <strong>{best_m["bulan_label"].rstrip("*")}</strong> ({fmt_rp_short(best_m["total_penjualan"])}).{partial_txt}</div>'
        )

with r1_c2:
    with st.container(border=True):
        render_html(
            """
            <div class="card-head">
                <div class="card-title">Konsistensi Margin Laba Bersih % (KPI 2)</div>
                <div class="card-sub">Realisasi margin bulanan terhadap ambang batas target 30,00%</div>
            </div>
            """
        )
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=monthly_kpi["bulan_label"],
                y=monthly_kpi["margin_pct"],
                mode="lines+markers+text",
                name="Margin Laba",
                text=[fmt_pct(v, 1) for v in monthly_kpi["margin_pct"]],
                textposition=["bottom center" if i == 0 else "top center" for i in range(len(monthly_kpi))],
                cliponaxis=False,
                textfont=dict(size=10.5, color="#111827"),
                line=dict(color="#2563EB", width=2.5),
                marker=dict(size=7, color="#FFFFFF", line=dict(color="#2563EB", width=2.2)),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.07)",
                hovertemplate="<b>%{x}</b><br>Margin: %{y:.2f}%<extra></extra>",
            )
        )
        fig2.add_hline(y=target_margin, line_dash="dash", line_color="#DC2626", line_width=1.4)
        fig2.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines", name="Target 30%",
                line=dict(color="#DC2626", width=1.4, dash="dash"),
            )
        )
        y_top = max(float(monthly_kpi["margin_pct"].max()) + 14, 52)
        fig2.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(type="category", showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6", title=None, ticksuffix="%", range=[0, y_top]),
        )
        show_chart(fig2, height=330, top_margin=48, bottom_margin=48, left_margin=36, right_margin=24)
        n_ok = int((monthly_kpi["margin_pct"] >= target_margin).sum())
        render_html(
            f'<div class="chart-note"><strong>{n_ok} dari {len(monthly_kpi)} bulan</strong> memenuhi target margin ≥ {fmt_pct(target_margin)}.{partial_txt}</div>'
        )

render_html("<div style='height: 0.75rem;'></div>")
r2_c1, r2_c2 = st.columns([1.45, 1], gap="medium")

# Gambar 3 (Top 10 Produk): Aman diganti hijau (#059669), ruang kanan & sumbu X diperlebar agar tidak terpotong
with r2_c1:
    with st.container(border=True):
        render_html(
            """
            <div class="card-head">
                <div class="card-title">Top 10 Produk Penyumbang Laba & Kesiapan Stok (KPI 3)</div>
                <div class="card-sub">Kontributor laba utama berdasarkan status stok terkini</div>
            </div>
            """
        )
        top10_plot = top10_produk.sort_values("total_laba", ascending=True).copy()
        top10_plot["lbl"] = top10_plot["total_laba"].apply(fmt_jt)
        fig3 = px.bar(
            top10_plot,
            x="total_laba",
            y="nama_produk",
            color="status_stok",
            orientation="h",
            color_discrete_map={"Aman": "#059669", "Stok Menipis": "#DC2626"},
            custom_data=["total_unit", "stok_akhir", "lokasi_rak"],
            text="lbl",
        )
        fig3.update_traces(
            marker_line_width=0,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10.5, color="#111827"),
            hovertemplate=(
                "<b>%{y}</b><br>Total Laba: Rp %{x:,.0f}<br>Terjual: %{customdata[0]} unit"
                "<br>Sisa Stok: %{customdata[1]} unit<br>Lokasi: %{customdata[2]}<extra></extra>"
            ),
        )
        fig3.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(
                showgrid=True,
                gridcolor="#F3F4F6",
                title=None,
                **rupiah_axis(float(top10_plot["total_laba"].max()), n_ticks=4, pad=1.28),
            ),
            yaxis=dict(showgrid=False, title=None),
        )
        show_chart(fig3, height=375, top_margin=46, bottom_margin=48, left_margin=24, right_margin=56)
        if top10_menipis.empty:
            render_html('<div class="chart-note">Seluruh Top 10 produk penyumbang laba berada pada status stok <strong>Aman</strong> (hijau).</div>')
        else:
            nama_risiko = ", ".join(top10_menipis["nama_produk"].head(3))
            render_html(
                f'<div class="chart-note"><strong>{len(top10_menipis)} dari 10</strong> produk berstatus <strong>Stok Menipis</strong> (merah): {nama_risiko}; produk aman ditandai hijau.</div>'
            )

# Gambar 2 (Komposisi Omzet per Status Batch): Aktif diganti hijau (#059669)
with r2_c2:
    with st.container(border=True):
        render_html(
            """
            <div class="card-head">
                <div class="card-title">Komposisi Omzet per Status Batch (KPI 4)</div>
                <div class="card-sub">Proporsi penjualan produk aktif, non-batch, dan kedaluwarsa</div>
            </div>
            """
        )
        _order = ["Aktif", "Non-Batch", "Expired"]
        _colors = {"Aktif": "#059669", "Non-Batch": "#2563EB", "Expired": "#DC2626"}
        kb = kpi_batch.copy()
        kb["_o"] = kb["status_expired"].map({k: i for i, k in enumerate(_order)}).fillna(99)
        kb = kb.sort_values("_o")
        fig4 = go.Figure(
            go.Pie(
                labels=kb["status_expired"].astype(str),
                values=kb["total_omzet"],
                hole=0.68,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=[_colors.get(str(x), "#9CA3AF") for x in kb["status_expired"]],
                    line=dict(color="#FFFFFF", width=2.5),
                ),
                textinfo="none",
                hovertemplate="<b>%{label}</b><br>Omzet: Rp %{value:,.0f}<br>Proporsi: %{percent:.2%}<extra></extra>",
            )
        )
        fig4.update_layout(
            showlegend=False,
            annotations=[
                dict(
                    text=f"<b>{fmt_rp_short(total_omzet)}</b><br><span style='font-size:11px;color:#6B7280'>Total Omzet</span>",
                    x=0.5, y=0.5, font=dict(size=14, color="#111827"), showarrow=False,
                )
            ],
        )
        show_chart(fig4, height=235, top_margin=14, bottom_margin=14, left_margin=16, right_margin=16)
        _rows = ""
        for _, r in kb.iterrows():
            nm = str(r["status_expired"])
            pct = (r["total_omzet"] / total_omzet * 100) if total_omzet > 0 else 0.0
            warn = " dl-warn" if (nm == "Expired" and pct > 0) else ""
            _rows += (
                f'<div class="dl-row{warn}"><span class="dl-dot" style="background:{_colors.get(nm, "#9CA3AF")}"></span>'
                f'<span class="dl-name">{nm}</span><span class="dl-val">{fmt_rp(r["total_omzet"])}</span>'
                f'<span class="dl-pct">{fmt_pct(pct)}</span></div>'
            )
        render_html(f'<div class="donut-legend">{_rows}</div>')
        render_html(
            '<div class="chart-note">Status <strong>Aktif</strong> (hijau) · <strong>Non-Batch</strong> (biru) · Target KPI 4: <strong>0,00%</strong> omzet <strong>Expired</strong> (merah).</div>'
        )


# ==============================================================================
# 8. BAGIAN 2: PERAMALAN PENDAPATAN MINGGUAN — RANDOM FOREST (KPI 5)
# ==============================================================================
render_html(
    """
    <div class="sec-bar">
        <div class="sec-title">2. Proyeksi Pendapatan Mingguan — Random Forest Regressor</div>
        <div class="sec-desc">KPI 5 · Peramalan 2 minggu ke depan berbasis minggu penuh (≥ 5 hari aktif)</div>
    </div>
    """
)

p_left, p_right = st.columns([1.45, 1], gap="medium")

# Gambar 4 (Tren Pendapatan Aktual & Proyeksi): Aktual Mingguan diganti hijau (#059669), ruang sumbu & legenda ditata rapi
with p_left:
    with st.container(border=True):
        render_html(
            """
            <div class="card-head">
                <div class="card-title">Tren Pendapatan Aktual & Proyeksi (W+1 & W+2)</div>
                <div class="card-sub">Perbandingan deret waktu mingguan terhadap target Rp 2,50 Jt/minggu</div>
            </div>
            """
        )
        fig5 = go.Figure()
        fig5.add_trace(
            go.Scatter(
                x=weekly_full["minggu_mulai"],
                y=weekly_full["total_pendapatan"],
                mode="lines+markers",
                name="Aktual Mingguan",
                line=dict(color="#059669", width=2.5),
                marker=dict(size=6.5, color="#059669"),
                hovertemplate="<b>Minggu %{x|%d %b %Y}</b><br>Aktual: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig5.add_trace(
            go.Scatter(
                x=[weekly_full["minggu_mulai"].iloc[-1]] + list(df_pred["Awal_Minggu"]),
                y=[weekly_full["total_pendapatan"].iloc[-1]] + list(df_pred["Prediksi_Pendapatan"]),
                mode="lines+markers",
                name="Proyeksi W+1 & W+2",
                line=dict(color="#2563EB", width=2.5, dash="dash"),
                marker=dict(symbol="diamond", size=8, color="#2563EB"),
                hovertemplate="<b>%{x|%d %b %Y}</b><br>Proyeksi: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig5.add_vrect(
            x0=weekly_full["minggu_mulai"].iloc[-1],
            x1=df_pred["Awal_Minggu"].iloc[-1],
            fillcolor="rgba(37, 99, 235, 0.06)",
            line_width=0,
            layer="below",
        )
        fig5.add_hline(y=target_mingguan, line_dash="dot", line_color="#111827", line_width=1.4)
        fig5.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines", name="Target Rp 2,5 Jt/minggu",
                line=dict(color="#111827", width=1.4, dash="dot"),
            )
        )
        weekly_partial = weekly_all[weekly_all["jumlah_hari_aktif"] < 5]
        if not weekly_partial.empty:
            fig5.add_trace(
                go.Scatter(
                    x=weekly_partial["minggu_mulai"],
                    y=weekly_partial["total_pendapatan"],
                    mode="markers",
                    name="Minggu parsial (diabaikan)",
                    customdata=weekly_partial["jumlah_hari_aktif"],
                    marker=dict(symbol="circle-open", size=8, color="#9CA3AF", line=dict(width=1.8, color="#9CA3AF")),
                    hovertemplate="<b>Minggu %{x|%d %b %Y}</b><br>Parsial: Rp %{y:,.0f}<br>Hari aktif: %{customdata}<extra></extra>",
                )
            )
        max_y5 = float(max(weekly_all["total_pendapatan"].max(), df_pred["Prediksi_Pendapatan"].max(), target_mingguan))
        fig5.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
            xaxis=dict(showgrid=False, title=None, tickformat="%d %b", nticks=7),
            yaxis=dict(showgrid=True, gridcolor="#F3F4F6", title=None, **rupiah_axis(max_y5, pad=1.18)),
        )
        _x_min = weekly_all["minggu_mulai"].min() - pd.Timedelta(days=5)
        _x_max = max(weekly_all["minggu_mulai"].max(), df_pred["Awal_Minggu"].max()) + pd.Timedelta(days=14)
        fig5.update_xaxes(range=[_x_min, _x_max], tickformat="%d %b", dtick=14 * 86400000)
        show_chart(fig5, height=370, top_margin=56, bottom_margin=52, left_margin=24, right_margin=44)
        render_html(
            '<div class="chart-note"><strong>Garis hijau</strong> = aktual minggu penuh (≥ 5 hari aktif) · <strong>Biru putus-putus</strong> = proyeksi model · <strong>Lingkaran kosong</strong> = minggu parsial.</div>'
        )
        _last_full_end = weekly_full["minggu_mulai"].iloc[-1] + pd.Timedelta(days=6)
        _data_end = df_raw["tanggal"].max()
        if _data_end.normalize() > _last_full_end.normalize():
            render_html(
                f'<div class="note note-info">Data transaksi tercatat sampai <strong>{_data_end.strftime("%d %b %Y")}</strong>, sedangkan minggu penuh terakhir berakhir <strong>{_last_full_end.strftime("%d %b %Y")}</strong>; proyeksi <em>Minggu +1</em> dimulai <strong>{df_pred["Periode"].iloc[0]}</strong>.</div>'
            )

with p_right:
    with st.container(border=True):
        render_html(
            """
            <div class="card-head">
                <div class="card-title">Hasil Proyeksi & Evaluasi Holdout</div>
                <div class="card-sub">Perbandingan terhadap target Rp 2.500.000 & uji 3 minggu terakhir</div>
            </div>
            """
        )
        pred_rows_html = ""
        for _, row in df_pred.iterrows():
            pred_rows_html += (
                f"<tr>"
                f"<td><strong>{row['Horizon']}</strong><br><span style='font-size:0.73rem;color:#6B7280'>{row['Periode']}</span></td>"
                f"<td class='text-right font-mono'>{fmt_rp(row['Prediksi_Pendapatan'])}</td>"
                f"<td class='text-right'>{status_dot(row['Status'])}</td>"
                f"</tr>"
            )
        render_html(
            f"""
            <div class="table-wrap"><table class="bi-table">
                <thead><tr><th>Periode</th><th class="text-right">Prediksi</th><th class="text-right">Status</th></tr></thead>
                <tbody>{pred_rows_html}</tbody>
            </table></div>
            <div class="eval-grid">
                <div class="eval-cell"><div class="eval-lbl">MAE</div><div class="eval-num">{fmt_rp(mae)}</div></div>
                <div class="eval-cell"><div class="eval-lbl">RMSE</div><div class="eval-num">{fmt_rp(rmse)}</div></div>
                <div class="eval-cell"><div class="eval-lbl">MAPE</div><div class="eval-num">{fmt_pct(mape)}</div></div>
                <div class="eval-cell"><div class="eval-lbl">R² Score</div><div class="eval-num">{fmt_dec(r2, 4)}</div></div>
            </div>
            """
        )
        if r2 < 0:
            render_html(
                f'<div class="note note-warn">R² bernilai negatif pada {len(weekly_full)} minggu data penuh; gunakan proyeksi KPI 5 sebagai <strong>indikasi awal</strong>.</div>'
            )
        else:
            render_html(
                f'<div class="note note-info">Model dilatih pada {len(weekly_full)} minggu data penuh; nilai MAE, RMSE, dan MAPE yang lebih kecil menunjukkan error lebih rendah.</div>'
            )


# ==============================================================================
# 9. BAGIAN 3: REKOMENDASI & REKAPITULASI 5 KPI
# ==============================================================================
render_html(
    """
    <div class="sec-bar">
        <div class="sec-title">3. Rekomendasi Strategis & Rekapitulasi 5 KPI</div>
        <div class="sec-desc">Tindak lanjut operasional berdasarkan kondisi data terfilter</div>
    </div>
    """
)

if not top10_menipis.empty:
    top_risk = top10_menipis.iloc[0]
    rec1_item = (
        f"Lakukan <i>reorder</i> prioritas untuk <strong>{top_risk['nama_produk']}</strong> "
        f"(laba {fmt_rp(top_risk['total_laba'])}, sisa stok {int(top_risk['stok_akhir'])} unit di <i>{top_risk['lokasi_rak']}</i>)."
    )
else:
    rec1_item = "Seluruh Top 10 produk penyumbang laba pada filter aktif saat ini berada pada status stok <strong>Aman</strong>."

rec2_item = (
    f"Tercatat <strong>{fmt_pct(realisasi_expired_pct)} omzet ({fmt_rp(realisasi_expired_rp)})</strong> berasal dari batch berstatus <i>Expired</i>."
    if realisasi_expired_pct > 0
    else "Tidak ada penjualan dari batch <i>Expired</i> pada filter aktif; pertahankan disiplin FEFO."
)

margin_ok = margin_laba >= target_margin
rec3_item = (
    f"Margin laba <strong>{fmt_pct(margin_laba)}</strong> {'di atas' if margin_ok else 'di bawah'} target {fmt_pct(target_margin)}, "
    f"dengan proyeksi <strong>{fmt_rp_short(df_pred['Prediksi_Pendapatan'].min())} – {fmt_rp_short(df_pred['Prediksi_Pendapatan'].max())}/minggu</strong>."
)

cls1, lbl1 = ("ac-high", "Prioritas Tinggi · KPI 3") if not top10_menipis.empty else ("ac-ok", "Terkendali · KPI 3")
cls2, lbl2 = ("ac-med", "Audit Operasional · KPI 4") if realisasi_expired_pct > 0 else ("ac-ok", "Terkendali · KPI 4")
cls3, lbl3 = ("ac-ok", "Keuangan & Proyeksi · KPI 1, 2 & 5") if margin_ok else ("ac-med", "Evaluasi Margin · KPI 2")

render_html(
    f"""
    <div class="rec-grid">
        <div class="rec-card {cls1}">
            <div class="rec-kicker">{lbl1}</div>
            <div class="rec-title">Restock Produk Laba Tertinggi</div>
            <ul class="rec-body">
                <li>{rec1_item}</li>
                <li>Aktifkan peringatan saat <code>stok_akhir &le; stok_minimum</code> agar tidak terjadi <i>lost sales</i>.</li>
            </ul>
        </div>
        <div class="rec-card {cls2}">
            <div class="rec-kicker">{lbl2}</div>
            <div class="rec-title">Pengendalian Batch Kedaluwarsa (FEFO)</div>
            <ul class="rec-body">
                <li>{rec2_item}</li>
                <li>Terapkan rotasi <strong>FEFO</strong> dengan pengingat 90 hari sebelum kedaluwarsa dan blokir transaksi POS otomatis.</li>
            </ul>
        </div>
        <div class="rec-card {cls3}">
            <div class="rec-kicker">{lbl3}</div>
            <div class="rec-title">Pengelolaan Kas & Pengadaan Mingguan</div>
            <ul class="rec-body">
                <li>{rec3_item}</li>
                <li>Sesuaikan alokasi pengadaan mingguan pada SKU <i>fast-moving</i> bermargin tinggi.</li>
            </ul>
        </div>
    </div>
    """
)

with st.container(border=True):
    render_html(
        """
        <div class="card-head">
            <div class="card-title">Rekapitulasi Evaluasi 5 KPI Balanced Scorecard</div>
            <div class="card-sub">Ringkasan target strategis dan realisasi aktual periode terfilter</div>
        </div>
        """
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
            f"<td class='text-right'>{status_dot(row['Status'])}</td>"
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
        """
    )

render_html(
    f"""
    <div class="app-footer">
        Dashboard Penjualan & Inventori Apotek · DWBI Kelompok 6 · Periode {tgl_min} – {tgl_max}
    </div>
    """
)
