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
    """Plotly dengan warna teks eksplisit, tidak mengikuti tema gelap/terang browser."""
    fig.update_layout(template="plotly_white", legend_font=dict(color="#334155", size=12))
    fig.update_xaxes(tickfont=dict(color="#475569", size=11), linecolor="#CBD5E1", zeroline=False)
    fig.update_yaxes(tickfont=dict(color="#475569", size=11), zeroline=False)
    try:
        st.plotly_chart(fig, theme=None, config=PLOTLY_CFG, **_STRETCH)
    except TypeError:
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

        /* ---- Perbaikan v3: tema terang paksa, kartu, grid, tabel ---- */
        :root, .stApp { color-scheme: light; }
        [class*="st-key-card-"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
            padding: 1.15rem 1.3rem !important;
            overflow: visible !important;
        }
        [class*="st-key-card-pred"] { min-height: 575px; }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 1rem;
            align-items: stretch;
            margin-bottom: 0.5rem;
        }
        .kpi-card { justify-content: flex-start; height: auto; }
        .kpi-card .kpi-code { color: #0F172A; font-weight: 700; letter-spacing: 0.04em; }
        .kpi-persp { font-size: 0.72rem; color: #64748B; margin-top: 1px; }
        .kpi-card .kpi-meta-row { align-items: flex-start; margin-bottom: 0.7rem; }
        .kpi-card .kpi-sub { margin-bottom: 0.8rem; }
        .kpi-card .kpi-footer { margin-top: auto; }

        .rec-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            align-items: stretch;
        }
        .rec-card { height: auto; }
        .rec-body li { font-size: 0.84rem; line-height: 1.55; margin-bottom: 0.35rem; }
        .rec-body code {
            background: #F1F5F9; color: #0F172A; border-radius: 4px;
            padding: 1px 5px; font-size: 0.78rem;
        }

        div[data-testid="stMarkdownContainer"] table.bi-table th,
        div[data-testid="stMarkdownContainer"] table.bi-table td,
        .bi-table th, .bi-table td {
            border: 0 !important;
            border-bottom: 1px solid #F1F5F9 !important;
        }
        .bi-table thead th {
            border-top: 1px solid #E2E8F0 !important;
            border-bottom: 1px solid #E2E8F0 !important;
        }
        .bi-table { border: 0 !important; }

        .chart-note {
            font-size: 0.78rem; color: #475569; line-height: 1.5;
            margin-top: 0.35rem; padding-top: 0.55rem; border-top: 1px dashed #E2E8F0;
        }
        .note {
            border-radius: 9px; padding: 0.65rem 0.85rem; font-size: 0.8rem;
            line-height: 1.5; margin-top: 0.8rem;
        }
        .note-warn { background: #FFFBEB; border: 1px solid #FDE68A; color: #92400E; }
        .note-info { background: #F0F9FF; border: 1px solid #BAE6FD; color: #075985; }
        .legend-strip {
            font-size: 0.78rem; color: #64748B; margin: -0.35rem 0 1rem 0;
        }
        .legend-strip b { color: #334155; }

        @media (max-width: 1100px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .rec-grid { grid-template-columns: 1fr; }
            [class*="st-key-card-pred"] { min-height: 0; }
        }
        @media (max-width: 640px) {
            .kpi-grid { grid-template-columns: 1fr; }
        }

        /* ---- v4: tampilan lebih tegas & rapi ---- */
        .exec-header { background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%); }
        .chart-title { display: flex; align-items: center; gap: 0.55rem; }
        .chip {
            width: 30px; height: 30px; border-radius: 8px; flex-shrink: 0;
            display: inline-flex; align-items: center; justify-content: center;
            background: #F0FDFA; border: 1px solid #CCFBF1; font-size: 0.95rem;
        }
        .chip-ok { background: #ECFDF5; border-color: #A7F3D0; }
        .chip-no { background: #FEF2F2; border-color: #FECACA; }
        .kpi-badge {
            margin-left: auto; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em;
            color: #0F766E; background: #F0FDFA; border: 1px solid #99F6E4;
            border-radius: 999px; padding: 2px 9px; white-space: nowrap;
        }
        .kpi-valrow { display: flex; align-items: center; justify-content: space-between; gap: 0.4rem; margin-bottom: 0.25rem; }
        .kpi-valrow .kpi-value { margin-bottom: 0; }

        .donut-legend { display: flex; flex-direction: column; gap: 2px; margin-top: 0.2rem; }
        .dl-row {
            display: grid; grid-template-columns: 14px 1fr auto 76px; align-items: center;
            gap: 0.6rem; padding: 0.45rem 0.65rem; border-radius: 8px; font-size: 0.82rem;
        }
        .dl-row:nth-child(odd) { background: #F8FAFC; }
        .dl-dot { width: 10px; height: 10px; border-radius: 3px; }
        .dl-name { font-weight: 600; color: #0F172A; }
        .dl-val { color: #475569; font-variant-numeric: tabular-nums; }
        .dl-pct { text-align: right; font-weight: 700; color: #0F172A; font-variant-numeric: tabular-nums; }
        .dl-warn .dl-pct { color: #BE123C; }
        [class*="st-key-card-row2"] { min-height: 545px; }

        @media (max-width: 1280px) { .kpi-valrow .chip { display: none; } }
        @media (max-width: 1100px) { [class*="st-key-card-row2"] { min-height: 0; } }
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


def status_pill(status: str, short: bool = False) -> str:
    if status == "TERCAPAI":
        return '<span class="pill-ok">✓ Tercapai</span>'
    return f'<span class="pill-no">✕ {"Belum" if short else "Belum Tercapai"}</span>'


def fmt_dec(v: float, d: int = 2) -> str:
    """Angka desimal gaya Indonesia (koma)."""
    return f"{v:.{d}f}".replace(".", ",")


def fmt_pct(v: float, d: int = 2) -> str:
    return f"{fmt_dec(v, d)}%"


def card(name: str):
    """Kartu putih bergaya konsisten. Memakai key agar CSS tidak bergantung struktur internal Streamlit."""
    try:
        return st.container(key=f"card-{name}")
    except TypeError:  # Streamlit versi lama
        return st.container(border = True)


def fmt_jt(v: float) -> str:
    """Label singkat untuk batang: 11,3 Jt / 850 Rb."""
    if abs(v) >= 1_000_000:
        return f"{v / 1e6:.1f}".replace(".", ",") + " Jt"
    if abs(v) >= 1_000:
        return f"{v / 1e3:.0f} Rb"
    return f"{v:.0f}"


def chart_note(text: str):
    render_html(f'<div class="chart-note">{text}</div>')


def rupiah_axis(max_val: float, n_ticks: int = 5, pad: float = 1.06) -> dict:
    """Sumbu Rupiah ringkas: Rp 2,5 Jt / Rp 500 Rb (bukan 'M' ala SI yang ambigu)."""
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

    return dict(tickmode="array", tickvals=vals, ticktext=[lab(v) for v in vals], tickprefix="", range=[0, max(vals[-1], max_val * pad)])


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

with card("filter"):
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
    return weekly_full, df_pred, mae, rmse, mape, r2, weekly_df


weekly_full, df_pred, mae, rmse, mape, r2, weekly_all = run_forecast(df_raw)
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
    <div class="legend-strip">
        <b>Cara membaca:</b> ✓ Tercapai = memenuhi target · ✕ Belum = belum memenuhi target ·
        * = data bulan belum penuh · arahkan kursor ke ⓘ untuk definisi KPI
    </div>
    <div id="kpi-ringkasan"></div>
    """
)

# ==============================================================================
# 7. BARIS 5 KARTU KPI (SIMETRIS & RAPI)
# ==============================================================================
kpi3_sub = (
    f"{top10_menipis.iloc[0]['nama_produk']} (sisa {int(top10_menipis.iloc[0]['stok_akhir'])} unit)"
    if not top10_menipis.empty
    else "Seluruh Top 10 stok aman"
)

KPI_HELP = {
    "KPI 1": "Total penjualan (omzet) dan laba kotor pada periode dan filter terpilih.",
    "KPI 2": "Laba kotor dibagi omzet, dalam persen. Selisih ditulis dalam poin persentase.",
    "KPI 3": "Jumlah produk dari Top 10 penyumbang laba yang stoknya sudah menipis. Idealnya 0.",
    "KPI 4": "Porsi omzet yang berasal dari batch kedaluwarsa. Idealnya 0%.",
    "KPI 5": "Prediksi pendapatan minggu berikutnya setelah minggu lengkap terakhir (Random Forest). Bersifat indikatif; rincian W+1 dan W+2 ada di panel Hasil Proyeksi.",
}

cards_data = [
    ("KPI 1", "Keuangan", "Total Omzet &amp; Laba", fmt_rp_short(total_omzet),
     f"Laba kotor: {fmt_rp_short(total_laba)}", "Target: Omzet ≥ Rp 30 Jt · Laba ≥ Rp 9 Jt", status_kpi1),
    ("KPI 2", "Keuangan", "Margin Laba Bersih", fmt_pct(margin_laba),
     f"{fmt_dec(margin_laba - target_margin, 2).replace('-', '−') if margin_laba < target_margin else '+' + fmt_dec(margin_laba - target_margin, 2)} poin dari target",
     "Target: ≥ 30,00%", status_kpi2),
    ("KPI 3", "Proses Internal", "Stok Menipis (Top 10 Produk)", f"{len(top10_menipis)} Produk",
     kpi3_sub, "Target: 0 produk stok menipis", status_kpi3),
    ("KPI 4", "Proses Internal", "Omzet dari Batch Expired", fmt_pct(realisasi_expired_pct),
     f"Nilai omzet: {fmt_rp(realisasi_expired_rp)}", "Target: 0,00% (Zero Expired Sales)", status_kpi4),
    ("KPI 5", "Prediktif AI", "Proyeksi Minggu +1", fmt_rp_short(df_pred["Prediksi_Pendapatan"].iloc[0]),
     f"{df_pred['Periode'].iloc[0]} · indikatif",
     "Target: ≥ Rp 2,50 Jt / minggu", status_kpi5),
]

KPI_ICON = {"KPI 1": "💰", "KPI 2": "📈", "KPI 3": "📦", "KPI 4": "⏳", "KPI 5": "🤖"}
kpi_cards_html = ""
for code, persp, name, val, sub, target_txt, stat in cards_data:
    top_cls = "kpi-top-ok" if stat == "TERCAPAI" else "kpi-top-no"
    kpi_cards_html += (
        f'<div class="kpi-card {top_cls}">'
        f'<div class="kpi-meta-row"><div><div class="kpi-code">{code}</div>'
        f'<div class="kpi-persp">{persp}</div></div>{status_pill(stat, short=True)}</div>'
        f'<div class="kpi-name" title="{KPI_HELP[code]}">{name}<span class="kpi-info">ⓘ</span></div>'
        f'<div class="kpi-valrow"><div class="kpi-value">{val}</div>'
        f'<span class="chip {"chip-ok" if stat == "TERCAPAI" else "chip-no"}">{KPI_ICON[code]}</span></div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'<div class="kpi-footer">{target_txt}</div>'
        f"</div>"
    )
render_html(f'<div class="kpi-grid">{kpi_cards_html}</div>')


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

BULAN_ID = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
            7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"}
_last_day_by_month = df_raw.groupby("bulan")["tanggal"].max()


def month_is_partial(b: str) -> bool:
    """True bila data bulan tsb belum sampai akhir bulan (data parsial)."""
    return _last_day_by_month[b].date() < pd.Period(b).end_time.date()


def label_bulan(b: str) -> str:
    y, m = b.split("-")
    return f"{BULAN_ID[int(m)]} {y}" + ("*" if month_is_partial(b) else "")


monthly_kpi = df.groupby("bulan")[["total_penjualan", "laba"]].sum().reset_index()
monthly_kpi["margin_pct"] = (monthly_kpi["laba"] / monthly_kpi["total_penjualan"]) * 100
monthly_kpi["bulan_label"] = monthly_kpi["bulan"].apply(label_bulan)
partial_notes = [
    f"<strong>{label_bulan(b).rstrip('*')}</strong> baru berisi data sampai {_last_day_by_month[b].strftime('%d %b %Y')}"
    for b in monthly_kpi["bulan"] if month_is_partial(b)
]
partial_txt = (" <strong>*</strong> " + "; ".join(partial_notes) + " (belum satu bulan penuh, tidak setara dengan bulan lain).") if partial_notes else ""

r1_c1, r1_c2 = st.columns(2, gap="medium")

with r1_c1:
    with card("row1-left"):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">📊</span><span>Tren Omzet & Laba Kotor Bulanan</span><span class="kpi-badge">KPI 1</span></div>
                <div class="chart-desc">Perbandingan total pendapatan penjualan dan laba kotor operasional per periode</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig1 = go.Figure()
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan_label"],
                y=monthly_kpi["total_penjualan"],
                name="Total Omzet",
                marker_color="#0F766E",
                text=[fmt_jt(v) for v in monthly_kpi["total_penjualan"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color="#0F766E"),
                hovertemplate="<b>%{x}</b><br>Omzet: Rp %{y:,.0f}<extra></extra>",
            )
        )
        fig1.add_trace(
            go.Bar(
                x=monthly_kpi["bulan_label"],
                y=monthly_kpi["laba"],
                name="Laba Kotor",
                marker_color="#38BDF8",
                text=[fmt_jt(v) for v in monthly_kpi["laba"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=11, color="#0369A1"),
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
        fig1.update_xaxes(type="category")
        fig1.update_yaxes(**rupiah_axis(float(monthly_kpi[["total_penjualan", "laba"]].max().max()), pad=1.2))
        fig1.update_traces(marker_line_width=0)
        show_chart(fig1)
        best_m = monthly_kpi.loc[monthly_kpi["total_penjualan"].idxmax()]
        chart_note(
            f"Omzet tertinggi: <strong>{best_m['bulan_label'].rstrip('*')}</strong> ({fmt_rp_short(best_m['total_penjualan'])}). "
            f"Laba kotor = omzet dikurangi harga pokok.{partial_txt}"
        )

with r1_c2:
    with card("row1-right"):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">📈</span><span>Konsistensi Margin Laba Bersih %</span><span class="kpi-badge">KPI 2</span></div>
                <div class="chart-desc">Realisasi rasio profitabilitas tiap bulan terhadap ambang batas target 30,00%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=monthly_kpi["bulan_label"],
                y=monthly_kpi["margin_pct"],
                mode="lines+markers+text",
                name="Margin Laba",
                text=[fmt_pct(v, 1) for v in monthly_kpi["margin_pct"]],
                cliponaxis=False,
                textposition="top center",
                textfont=dict(size=11, color="#0F172A"),
                line=dict(color="#2563EB", width=3),
                marker=dict(size=8, color="#FFFFFF", line=dict(color="#2563EB", width=2.5)),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)",
                hovertemplate="<b>%{x}</b><br>Margin: %{y:.2f}%<extra></extra>",
            )
        )
        fig2.add_hline(y=target_margin, line_dash="dash", line_color="#DC2626", line_width=1.5)
        fig2.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines", name=f"Target {fmt_pct(target_margin, 0)}",
                line=dict(color="#DC2626", width=1.5, dash="dash"),
            )
        )
        y_top = max(float(monthly_kpi["margin_pct"].max()) + 10, 42)
        fig2.update_layout(
            **BASE_LAYOUT,
            height=300,
            margin=dict(l=10, r=10, t=35, b=10),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
            xaxis=dict(showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, ticksuffix="%", range=[0, y_top]),
        )
        fig2.update_xaxes(type="category")
        show_chart(fig2)
        n_ok = int((monthly_kpi["margin_pct"] >= target_margin).sum())
        chart_note(
            f"<strong>{n_ok} dari {len(monthly_kpi)} bulan</strong> memenuhi target margin ≥ {fmt_pct(target_margin)}. "
            f"Garis putus-putus merah = batas target.{partial_txt}"
        )

render_html("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
r2_c1, r2_c2 = st.columns([1.45, 1], gap="medium")

with r2_c1:
    with card("row2-left"):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">🏆</span><span>Top 10 Produk Penyumbang Laba & Kesiapan Stok</span><span class="kpi-badge">KPI 3</span></div>
                <div class="chart-desc">Pemetaan kontributor laba utama untuk mendeteksi risiko kekosongan stok (stok menipis)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        top10_plot = top10_produk.sort_values("total_laba", ascending=True).copy()
        top10_plot["lbl"] = top10_plot["total_laba"].apply(fmt_jt)
        fig3 = px.bar(
            top10_plot,
            x="total_laba",
            y="nama_produk",
            color="status_stok",
            orientation="h",
            color_discrete_map={"Aman": "#0F766E", "Stok Menipis": "#E11D48"},
            custom_data=["total_unit", "stok_akhir", "lokasi_rak"],
            text="lbl",
        )
        fig3.update_traces(
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color="#334155"),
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
        fig3.update_xaxes(**rupiah_axis(float(top10_plot["total_laba"].max()), pad=1.2))
        show_chart(fig3)
        if top10_menipis.empty:
            chart_note("Seluruh Top 10 produk laba tertinggi berstatus <strong>Aman</strong>.")
        else:
            nama_risiko = ", ".join(top10_menipis["nama_produk"].head(3))
            chart_note(
                f"<strong>{len(top10_menipis)} dari 10</strong> produk laba tertinggi berstatus <strong>Stok Menipis</strong> "
                f"(merah): {nama_risiko}. Segera lakukan restock."
            )

with r2_c2:
    with card("row2-right"):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">🧪</span><span>Komposisi Omzet per Status Batch</span><span class="kpi-badge">KPI 4</span></div>
                <div class="chart-desc">Proporsi penjualan produk aktif, non-batch, dan batch kedaluwarsa</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _order = ["Aktif", "Non-Batch", "Expired"]
        _colors = {"Aktif": "#059669", "Non-Batch": "#0284C7", "Expired": "#E11D48"}
        kb = kpi_batch.copy()
        kb["_o"] = kb["status_expired"].map({k: i for i, k in enumerate(_order)}).fillna(99)
        kb = kb.sort_values("_o")
        fig4 = go.Figure(
            go.Pie(
                labels=kb["status_expired"].astype(str),
                values=kb["total_omzet"],
                hole=0.7,
                sort=False,
                direction="clockwise",
                marker=dict(colors=[_colors.get(str(x), "#94A3B8") for x in kb["status_expired"]],
                            line=dict(color="#FFFFFF", width=3)),
                textinfo="none",
                hovertemplate="<b>%{label}</b><br>Omzet: Rp %{value:,.0f}<br>Proporsi: %{percent:.2%}<extra></extra>",
            )
        )
        fig4.update_layout(
            **BASE_LAYOUT,
            height=250,
            margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False,
            annotations=[
                dict(
                    text=f"<b>{fmt_rp_short(total_omzet)}</b><br><span style='font-size:11px;color:#64748B'>Total Omzet</span>",
                    x=0.5, y=0.5, font=dict(size=15, color="#0F172A"), showarrow=False,
                )
            ],
        )
        show_chart(fig4)
        _rows = ""
        for _, r in kb.iterrows():
            nm = str(r["status_expired"])
            pct = (r["total_omzet"] / total_omzet * 100) if total_omzet > 0 else 0.0
            warn = " dl-warn" if (nm == "Expired" and pct > 0) else ""
            _rows += (
                f'<div class="dl-row{warn}"><span class="dl-dot" style="background:{_colors.get(nm, "#94A3B8")}"></span>'
                f'<span class="dl-name">{nm}</span><span class="dl-val">{fmt_rp(r["total_omzet"])}</span>'
                f'<span class="dl-pct">{fmt_pct(pct)}</span></div>'
            )
        render_html(f'<div class="donut-legend">{_rows}</div>')
        chart_note(
            "Target KPI 4: omzet dari batch <strong>Expired</strong> = <strong>0%</strong>. "
            "Persentase dihitung dari total omzet pada filter aktif."
        )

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
    with card("pred-left"):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">🔮</span><span>Tren Pendapatan Aktual & Proyeksi 2 Minggu Ke Depan (W+1 & W+2)</span><span class="kpi-badge">KPI 5</span></div>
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
        fig5.add_vrect(
            x0=weekly_full["minggu_mulai"].iloc[-1],
            x1=df_pred["Awal_Minggu"].iloc[-1],
            fillcolor="rgba(37, 99, 235, 0.07)",
            line_width=0,
            layer="below",
        )
        fig5.add_annotation(
            x=weekly_full["minggu_mulai"].iloc[-1], y=1, yref="paper", text="Area proyeksi",
            showarrow=False, xanchor="left", yanchor="top", font=dict(color="#2563EB", size=11),
        )
        fig5.add_hline(y=target_mingguan, line_dash="dot", line_color="#059669", line_width=1.6)
        fig5.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines", name="Target Rp 2,5 Jt/minggu",
                line=dict(color="#059669", width=1.6, dash="dot"),
            )
        )
        weekly_partial = weekly_all[weekly_all["jumlah_hari_aktif"] < 5]
        if not weekly_partial.empty:
            fig5.add_trace(
                go.Scatter(
                    x=weekly_partial["minggu_mulai"],
                    y=weekly_partial["total_pendapatan"],
                    mode="markers",
                    name="Minggu parsial (tidak dipakai model)",
                    customdata=weekly_partial["jumlah_hari_aktif"],
                    marker=dict(symbol="circle-open", size=9, color="#94A3B8", line=dict(width=2, color="#94A3B8")),
                    hovertemplate="<b>Minggu %{x|%d %b %Y}</b><br>Parsial: Rp %{y:,.0f}<br>Hari aktif: %{customdata}<extra></extra>",
                )
            )
        fig5.update_layout(
            **BASE_LAYOUT,
            height=395,
            margin=dict(l=10, r=15, t=72, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
            xaxis=dict(showgrid=False, title=None),
            yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title=None, tickprefix="Rp "),
        )
        fig5.update_xaxes(tickformat="%d %b", nticks=8)
        fig5.update_yaxes(**rupiah_axis(float(max(weekly_all["total_pendapatan"].max(), df_pred["Prediksi_Pendapatan"].max(), target_mingguan)), pad=1.08))
        show_chart(fig5)
        chart_note(
            "<strong>Garis hijau</strong> = data aktual (minggu lengkap, ≥ 5 hari aktif). "
            "<strong>Biru putus-putus + area biru</strong> = proyeksi, bukan data aktual. "
            "<strong>Titik abu-abu kosong</strong> = minggu parsial yang tidak dipakai model."
        )
        _last_full_end = weekly_full["minggu_mulai"].iloc[-1] + pd.Timedelta(days=6)
        _data_end = df_raw["tanggal"].max()
        if _data_end.normalize() > _last_full_end.normalize():
            render_html(
                f"""
                <div class="note note-info"><strong>Perhatikan periode:</strong> data transaksi tercatat sampai
                <strong>{_data_end.strftime('%d %b %Y')}</strong>, tetapi minggu lengkap terakhir berakhir
                <strong>{_last_full_end.strftime('%d %b %Y')}</strong>. Model hanya memakai minggu lengkap, sehingga
                <em>Minggu +1</em> dimulai <strong>{df_pred['Periode'].iloc[0]}</strong>, bukan setelah tanggal data terakhir.</div>
                """
            )

with p_right:
    with card("pred-right"):
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">🎯</span><span>Hasil Proyeksi & Evaluasi Model</span><span class="kpi-badge">KPI 5</span></div>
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
                <div class="eval-box"><div class="eval-label" title="Rata-rata selisih absolut prediksi vs aktual. Makin kecil makin baik.">MAE · rata-rata selisih</div><div class="eval-val">{fmt_rp(mae)}</div></div>
                <div class="eval-box"><div class="eval-label" title="Seperti MAE, tetapi memberi bobot lebih pada selisih besar. Makin kecil makin baik.">RMSE · selisih besar</div><div class="eval-val">{fmt_rp(rmse)}</div></div>
                <div class="eval-box"><div class="eval-label" title="Rata-rata persentase kesalahan prediksi. Makin kecil makin baik.">MAPE · % kesalahan</div><div class="eval-val">{fmt_pct(mape)}</div></div>
                <div class="eval-box"><div class="eval-label" title="Kecocokan model. 1 = sempurna, 0 = setara rata-rata, negatif = lebih buruk dari rata-rata.">R² · kecocokan</div><div class="eval-val">{fmt_dec(r2, 4)}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        _n_minggu = len(weekly_full)
        if r2 < 0:
            render_html(
                f"""
                <div class="note note-warn"><strong>Perlu diperhatikan:</strong> R² bernilai negatif, artinya model
                belum lebih akurat daripada sekadar memakai rata-rata historis. Model dilatih dari hanya
                {_n_minggu} minggu data, sehingga status KPI 5 dipakai sebagai <strong>indikasi awal</strong>,
                bukan jaminan.</div>
                """
            )
        else:
            render_html(
                f"""
                <div class="note note-info"><strong>Cara membaca:</strong> makin kecil MAE, RMSE, dan MAPE serta makin
                dekat R² ke 1, makin akurat model. Dilatih dari {_n_minggu} minggu data historis.</div>
                """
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

tag1_cls, tag1_txt = (
    ("rec-tag-high", "Prioritas Tinggi · KPI 3") if not top10_menipis.empty else ("rec-tag-opt", "Terkendali · KPI 3")
)
tag2_cls, tag2_txt = (
    ("rec-tag-med", "Audit Operasional · KPI 4") if realisasi_expired_pct > 0 else ("rec-tag-opt", "Terkendali · KPI 4")
)
rec2_item = (
    f"Tercatat <strong>{fmt_pct(realisasi_expired_pct)} omzet ({fmt_rp(realisasi_expired_rp)})</strong> berasal dari batch berstatus <i>Expired</i>."
    if realisasi_expired_pct > 0
    else "Tidak ada penjualan dari batch <i>Expired</i> pada filter aktif. Pertahankan disiplin FEFO."
)
margin_ok = margin_laba >= target_margin
tag3_cls, tag3_txt = (
    ("rec-tag-opt", "Pertumbuhan · KPI 1, 2 & 5") if margin_ok else ("rec-tag-med", "Perbaikan Margin · KPI 2")
)
rec3_item = (
    f"Margin laba <strong>{fmt_pct(margin_laba)}</strong> {'di atas' if margin_ok else 'di bawah'} target {fmt_pct(target_margin)}, "
    f"dengan proyeksi pendapatan <strong>{fmt_rp_short(df_pred['Prediksi_Pendapatan'].min())} – {fmt_rp_short(df_pred['Prediksi_Pendapatan'].max())}/minggu</strong> (indikatif)."
)

render_html(
    f"""
    <div class="rec-grid">
        <div class="rec-card">
            <span class="rec-tag {tag1_cls}">{tag1_txt}</span>
            <div class="rec-title">Restock Prioritas Produk Laba Tertinggi</div>
            <ul class="rec-body">
                <li>{rec1_item}</li>
                <li>Aktifkan notifikasi otomatis (<i>reorder point alert</i>) saat <code>stok_akhir &le; stok_minimum</code> untuk mencegah <i>lost sales</i>.</li>
            </ul>
        </div>
        <div class="rec-card">
            <span class="rec-tag {tag2_cls}">{tag2_txt}</span>
            <div class="rec-title">Eliminasi Penjualan Batch Expired (FEFO)</div>
            <ul class="rec-body">
                <li>{rec2_item}</li>
                <li>Terapkan rotasi <strong>FEFO (First Expired, First Out)</strong> dengan peringatan dini 90 hari sebelum kedaluwarsa serta blokir transaksi POS otomatis.</li>
            </ul>
        </div>
        <div class="rec-card">
            <span class="rec-tag {tag3_cls}">{tag3_txt}</span>
            <div class="rec-title">Optimalisasi Kas &amp; Pengadaan Mingguan</div>
            <ul class="rec-body">
                <li>{rec3_item}</li>
                <li>Alokasikan anggaran pengadaan mingguan secara proporsional pada produk <i>fast-moving</i> bermargin tinggi.</li>
            </ul>
        </div>
    </div>
    """
)

render_html("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

ringkasan_kpi = pd.DataFrame(
    [
        {"Kode": "KPI 1", "Perspektif BSC": "Keuangan", "Indikator": "Total Omzet & Laba Kotor", "Target": "Omzet ≥ Rp 30 Jt & Laba ≥ Rp 9 Jt", "Realisasi": f"Omzet {fmt_rp(total_omzet)} | Laba {fmt_rp(total_laba)}", "Status": status_kpi1},
        {"Kode": "KPI 2", "Perspektif BSC": "Keuangan", "Indikator": "Margin Laba Bersih (%)", "Target": "≥ 30,00%", "Realisasi": fmt_pct(margin_laba), "Status": status_kpi2},
        {"Kode": "KPI 3", "Perspektif BSC": "Proses Internal", "Indikator": "Kesiapan Stok Top 10 Produk", "Target": "0 Produk Top 10 Stok Menipis", "Realisasi": f"{len(top10_menipis)} Produk Top 10 Stok Menipis", "Status": status_kpi3},
        {"Kode": "KPI 4", "Perspektif BSC": "Proses Internal", "Indikator": "Rasio Penjualan Batch Expired", "Target": "0,00% (Zero Expired Sales)", "Realisasi": f"{fmt_pct(realisasi_expired_pct)} ({fmt_rp(realisasi_expired_rp)})", "Status": status_kpi4},
        {"Kode": "KPI 5", "Perspektif BSC": "Keuangan (Prediktif)", "Indikator": "Proyeksi Pendapatan Mingguan", "Target": "≥ Rp 2.500.000 / minggu", "Realisasi": f"W+1: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[0])} | W+2: {fmt_rp(df_pred['Prediksi_Pendapatan'].iloc[1])}", "Status": status_kpi5},
    ]
)

with card("rekap"):
    h_left, h_right, h_right2 = st.columns([3, 1, 1])
    with h_left:
        render_html(
            """
            <div class="chart-card-header">
                <div class="chart-title"><span class="chip">🧾</span><span>Tabel Rekapitulasi Evaluasi 5 KPI Balanced Scorecard</span></div>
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
