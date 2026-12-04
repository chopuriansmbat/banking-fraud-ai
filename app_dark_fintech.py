
import hashlib
import json
import os
import math
import inspect

from io import BytesIO
from pathlib import Path
from html import escape
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

CONTEXT_DIR = ROOT / "results/rag/hybrid_context_v2"
REPORT_DIR = ROOT / "results/llm/qwen_reports_v2"

BG = "#0A101C"
SURFACE = "#111B2D"
BORDER = "#233249"

TEAL = "#2DD4BF"
BLUE = "#38BDF8"
RED = "#FB7185"
GREEN = "#34D399"
PURPLE = "#A78BFA"
AMBER = "#FBBF24"

TEXT = "#F1F5F9"
MUTED = "#94A3B8"

DECISION_COLORS = {
    "Flagged": RED,
    "Not flagged": TEAL,
}

HISTORY_COLORS = {
    "fraud": RED,
    "legitimate": TEAL,
    "unknown": MUTED,
}

FEATURE_NAMES = {
    "amt": "Transaction amount",
    "amount": "Transaction amount",
    "amount_ratio": "Amount / historical mean",
    "amount_zscore": "Amount Z-score",
    "amount_to_max_ratio": "Amount / historical maximum",
    "tx_count_last_1h": "Transaction count — 1h",
    "tx_count_last_24h": "Transaction count — 24h",
    "tx_count_last_7d": "Transaction count — 7d",
    "amount_sum_last_1h": "Total transaction amount — 1h",
    "amount_sum_last_24h": "Total transaction amount — 24h",
    "amount_sum_last_7d": "Total transaction amount — 7d",
    "minutes_since_last_tx": "Minutes since last transaction",
    "hour": "Transaction hour",
    "hour_frequency": "Historical hour frequency",
    "distance_km": "Recorded coordinate distance",
    "category": "Merchant category",
    "category_frequency": "Historical category frequency",
    "category_amount_ratio": "Amount / category mean",
    "is_new_merchant": "Previously unseen merchant",
    "merchant_frequency": "Historical merchant frequency",
    "previous_merchant_count": "Previous merchant transactions",
    "previous_tx_count": "Previous transaction count",
}


# ============================================================
# PREMIUM DARK FINTECH DESIGN
# ============================================================

def apply_theme():

    st.markdown(
        """
<style>

:root {
    --background: #0A101C;
    --surface: #111B2D;
    --border: #233249;
    --primary: #2DD4BF;
    --text: #F1F5F9;
    --muted: #94A3B8;
}

.stApp {
    background: #0A101C;
    color: #F1F5F9;
}

[data-testid="stHeader"] {
    background: rgba(10,16,28,0.96);
    border-bottom: 1px solid #182538;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111B2D 0%,
        #0D1625 100%
    );
    border-right: 1px solid #233249;
}

[data-testid="stSidebar"][aria-expanded="true"] {
    width: 255px !important;
    min-width: 255px !important;
    max-width: 255px !important;
}

[data-testid="stSidebarContent"] {
    padding-top: 0.5rem;
}

.block-container {
    max-width: 1700px;
    padding-top: 3rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

h1, h2, h3 {
    color: #F1F5F9 !important;
    letter-spacing: -0.5px;
}

h1 {
    font-size: 30px !important;
}

h2 {
    font-size: 25px !important;
    font-weight: 650 !important;
}

h3 {
    font-size: 17px !important;
    font-weight: 600 !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #A0AEC3 !important;
    font-size: 12px !important;
}

[data-testid="stSidebar"] hr {
    border-color: #233249;
    margin-top: 12px;
    margin-bottom: 12px;
}

[data-testid="stSidebar"] .stButton button {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    color: #A8B6CA;
    min-height: 41px;
    justify-content: flex-start;
    text-align: left;
    padding: 8px 12px;
    transition: all 0.18s ease;
}

[data-testid="stSidebar"] .stButton button p {
    font-size: 13px !important;
    font-weight: 500;
}

[data-testid="stSidebar"] .stButton button:hover {
    background: #1B2A40;
    color: #F1F5F9;
    border-color: #2C4057;
}

[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"]
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(
        90deg,
        #17414A,
        #183141
    ) !important;
    border: 1px solid #28606A !important;
    color: #5EEAD4 !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
}

[data-testid="stVerticalBlockBorderWrapper"]:has(
    [data-testid="stPlotlyChart"]
) {
    background: #111B2D;
    border-radius: 14px;
}

[data-testid="stVerticalBlock"][style*="border"]:has(
    [data-testid="stPlotlyChart"]
) {
    background: #111B2D;
    border-radius: 14px;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    background: #111B2D;
    border-radius: 9px;
    border: 1px solid #233249;
}

[data-testid="stMetric"] {
    background: #111B2D;
    border: 1px solid #233249;
    border-radius: 12px;
    padding: 14px 17px;
}

[data-testid="stMetricValue"] {
    font-size: 25px !important;
}

[data-testid="stMetricLabel"] {
    color: #A8B6CA !important;
}

.stDownloadButton button {
    background: #14343F;
    border: 1px solid #28606A;
    color: #5EEAD4;
    border-radius: 8px;
    min-height: 43px;
}

.stDownloadButton button:hover {
    background: #1C4C53;
    color: #FFFFFF;
}

.brand {
    display: flex;
    align-items: center;
    gap: 11px;
    margin-bottom: 5px;
}

.brand-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 40px;
    height: 40px;
    background: linear-gradient(
        135deg,
        #176A71,
        #163543
    );
    border: 1px solid #327B80;
    border-radius: 11px;
    color: #5EEAD4;
    font-size: 25px;
}

.brand-name {
    font-size: 19px;
    font-weight: 750;
    color: #F1F5F9;
    letter-spacing: 0.5px;
}

.brand-subtitle {
    color: #94A3B8;
    font-size: 9px;
    letter-spacing: 1.8px;
}

.nav-label {
    color: #8293AB;
    font-size: 10px;
    letter-spacing: 1.8px;
    font-weight: 700;
    margin-top: 18px;
    margin-bottom: 8px;
}

.architecture {
    color: #A8B6CA;
    font-size: 11px;
    padding: 7px 9px;
    margin-bottom: 4px;
    background: #142135;
    border: 1px solid #233249;
    border-radius: 6px;
}

.mode-card {
    border: 1px solid #24505A;
    border-radius: 10px;
    padding: 12px;
    background: #112B36;
    font-size: 11px;
    color: #A8B6CA;
    line-height: 1.6;
}

.mode-title {
    color: #5EEAD4;
    font-weight: 600;
    margin-bottom: 5px;
}

.hero {
    padding: 21px 25px;
    border-radius: 14px;
    border: 1px solid #284657;
    background:
        radial-gradient(
            ellipse at 90% 0%,
            rgba(45,212,191,0.14),
            transparent 48%
        ),
        linear-gradient(
            110deg,
            #111B2D,
            #142B3D
        );
    margin-bottom: 10px;
}

.hero-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}

.eyebrow {
    color: #5EEAD4;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-mode {
    font-size: 10px;
    color: #A8B6CA;
    background: #172F3D;
    border: 1px solid #2E4E5D;
    border-radius: 20px;
    padding: 5px 10px;
}

.hero h1 {
    margin: 8px 0 4px 0;
    font-size: 27px !important;
    font-weight: 700;
}

.hero p {
    margin: 0;
    color: #A8B6CA;
    font-size: 12px;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(
        4,
        minmax(0, 1fr)
    );
    gap: 13px;
    margin: 10px 0 16px 0;
}

.kpi-card {
    background: linear-gradient(
        145deg,
        #162338,
        #111B2D 70%
    );
    border: 1px solid #293950;
    border-radius: 13px;
    padding: 15px 17px;
    min-height: 128px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.12);
    transition: all 0.2s ease;
}

.kpi-card:hover {
    border-color: #49627D;
}

.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 5px;
}

.kpi-label {
    color: #A8B6CA;
    font-size: 12px;
    font-weight: 500;
}

.kpi-icon {
    display: flex;
    justify-content: center;
    align-items: center;
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: #223249;
    font-size: 17px;
}

.kpi-value {
    font-size: clamp(20px,2vw,30px);
    font-weight: 750;
    letter-spacing: -1px;
    margin-top: 10px;
    line-height: 1.2;
    overflow-wrap: anywhere;
}

.kpi-description {
    color: #94A3B8;
    font-size: 10px;
    margin-top: 6px;
}

.kpi-track {
    background: #28374C;
    height: 4px;
    border-radius: 5px;
    overflow: hidden;
    margin-top: 12px;
}

.kpi-fill {
    height: 100%;
    border-radius: 5px;
}

.kpi-accent {
    height: 3px;
    width: 30px;
    border-radius: 5px;
    margin-top: 12px;
}

.chart-title {
    color: #E2E8F0;
    font-size: 15px;
    font-weight: 650;
    margin-bottom: 4px;
}

.chart-subtitle {
    color: #94A3B8;
    font-size: 11px;
    margin-bottom: 5px;
}

.case-status {
    border-radius: 10px;
    padding: 13px 16px;
    font-size: 13px;
    margin-bottom: 8px;
    line-height: 1.7;
}

.report-card {
    background: #111B2D;
    border: 1px solid #26364B;
    border-left: 3px solid #2DD4BF;
    border-radius: 10px;
    padding: 16px 19px;
    margin-bottom: 10px;
    color: #E2E8F0;
    font-size: 14px;
    line-height: 1.85;
}

.report-ref {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 10px;
    overflow-wrap: anywhere;
}

.footer {
    text-align: center;
    color: #74849B;
    font-size: 10px;
    letter-spacing: 1px;
    line-height: 1.8;
}

@media(max-width:1100px) {

    .kpi-grid {
        grid-template-columns: repeat(2,1fr);
    }

}

@media(max-width:600px) {

    .kpi-grid {
        grid-template-columns: 1fr;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

}



/* PREMIUM_FINTECH_POLISH */

/* APPLICATION BACKGROUND */

.stApp {
    background: radial-gradient(
        ellipse at 85% 0%,
        #101D30 0%,
        #0A101C 48%
    );
}

/* STREAMLIT HEADER */

[data-testid="stHeader"] {
    background: transparent;
    border-bottom: none;
}

[data-testid="stAppDeployButton"],
.stAppDeployButton {
    display: none !important;
}

/* MAIN CONTENT */

.block-container {
    max-width: 1800px !important;
    padding-top: 3.2rem !important;
    padding-left: 1.6rem !important;
    padding-right: 1.6rem !important;
    padding-bottom: 1.5rem !important;
}

[data-testid="stMainBlockContainer"] {
    max-width: 1800px !important;
}

/* SIDEBAR */

@media (min-width: 769px) {

    [data-testid="stSidebar"]:not([aria-expanded="false"]) {
        width: 248px !important;
        min-width: 248px !important;
        max-width: 248px !important;
    }

}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111C2D 0%,
        #0B1422 100%
    ) !important;
}

[data-testid="stSidebar"]
[data-testid="stVerticalBlock"] {
    gap: 0.4rem !important;
}

[data-testid="stSidebarContent"] {
    padding-top: 0 !important;
}

[data-testid="stSidebar"]
[data-testid="stSidebarUserContent"] {
    padding: 1.2rem 0.85rem !important;
}

[data-testid="stSidebar"] hr {
    margin-top: 12px !important;
    margin-bottom: 12px !important;
}

.brand {
    gap: 9px;
    margin-bottom: 12px;
}

.brand-icon {
    width: 35px;
    height: 35px;
    font-size: 22px;
    box-shadow: 0 0 18px rgba(45,212,191,0.12);
}

.brand-name {
    font-size: 17px;
}

.brand-subtitle {
    font-size: 8px;
    letter-spacing: 1.1px;
}

.nav-label {
    color: #91A3BD;
    font-size: 10px;
    margin-top: 12px;
    margin-bottom: 4px;
    letter-spacing: 1.4px;
}

/* NAVIGATION BUTTONS */

[data-testid="stSidebar"] .stButton {
    margin: 0 !important;
}

[data-testid="stSidebar"] .stButton button {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    min-height: 36px !important;
    padding: 7px 11px !important;
    border-radius: 7px !important;
    gap: 9px !important;
}

[data-testid="stSidebar"] .stButton button > div {
    justify-content: flex-start !important;
}

[data-testid="stSidebar"] .stButton button p {
    text-align: left !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    line-height: 1.2 !important;
}

[data-testid="stSidebar"]
.stButton button [data-testid="stMarkdownContainer"] {
    text-align: left !important;
}

[data-testid="stSidebar"] .stButton button:hover {
    background: #1A2B3E !important;
    border-color: #294055 !important;
}

[data-testid="stSidebar"]
button[data-testid="stBaseButton-primary"],
[data-testid="stSidebar"]
button[kind="primary"] {
    background: linear-gradient(
        90deg,
        rgba(45,212,191,0.18),
        rgba(45,212,191,0.04)
    ) !important;

    border: 1px solid #26575F !important;
    border-left: 3px solid #2DD4BF !important;
    color: #5EEAD4 !important;
}

/* SYSTEM ARCHITECTURE */

.architecture {
    padding: 6px 9px;
    font-size: 11px;
    margin-bottom: 2px;
    background: #142135;
}

.mode-card {
    padding: 10px;
    background: linear-gradient(
        120deg,
        #102C35,
        #132336
    );
}

/* COMPACT HERO HEADER */

.hero {
    padding: 16px 22px !important;
    margin-bottom: 3px !important;
    border-radius: 12px !important;

    background:
        radial-gradient(
            ellipse at 90% 0%,
            rgba(45,212,191,0.17),
            transparent 55%
        ),
        linear-gradient(
            115deg,
            #111B2D,
            #132A3A
        ) !important;
}

.hero h1 {
    font-size: 25px !important;
    font-weight: 700 !important;
    margin: 8px 0 4px 0 !important;
    padding: 0 !important;
    line-height: 1.25 !important;
}

.hero p {
    font-size: 12px !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1.5 !important;
}

.eyebrow {
    font-size: 10px;
    letter-spacing: 1.8px;
}

/* TYPOGRAPHY */

h2 {
    font-size: 23px !important;
    padding-top: 0.45rem !important;
    padding-bottom: 0.3rem !important;
}

h3 {
    font-size: 17px !important;
    padding-top: 0.25rem !important;
    padding-bottom: 0.25rem !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #ADBBD0 !important;
    font-size: 12px !important;
}

/* KPI CARDS */

.kpi-grid {
    gap: 11px !important;
    margin-top: 3px !important;
    margin-bottom: 6px !important;
}

.kpi-card {
    position: relative;
    overflow: hidden;

    min-height: 113px !important;
    padding: 13px 15px !important;

    background: linear-gradient(
        145deg,
        #16263C,
        #111B2D 72%
    ) !important;

    border: 1px solid #293C55;
    border-radius: 11px;

    box-shadow:
        0 5px 16px rgba(0,0,0,0.16),
        inset 0 1px 0 rgba(255,255,255,0.025);
}

.kpi-card::after {
    content: "";
    position: absolute;
    pointer-events: none;
    right: -15px;
    top: -30px;
    width: 100px;
    height: 100px;
    border-radius: 50%;
    background: radial-gradient(
        circle,
        rgba(56,189,248,0.055),
        transparent 70%
    );
}

.kpi-value {
    font-size: 27px !important;
    margin-top: 6px !important;
}

.kpi-label {
    font-size: 12px !important;
}

.kpi-description {
    font-size: 10px !important;
    color: #A8B6CA !important;
}

.kpi-icon {
    width: 29px;
    height: 29px;
    background: #203249;
}

.kpi-track {
    margin-top: 10px;
    height: 4px;
}

.kpi-fill {
    box-shadow: 0 0 9px rgba(255,255,255,0.12);
}

/* CHART CARDS */

[data-testid="stVerticalBlockBorderWrapper"]:has(
    [data-testid="stPlotlyChart"]
),
[data-testid="stVerticalBlock"][style*="border"]:has(
    [data-testid="stPlotlyChart"]
) {
    background: linear-gradient(
        155deg,
        #111D30,
        #101929
    ) !important;

    border: 1px solid #27374E !important;
    border-radius: 12px !important;

    box-shadow: 0 4px 14px rgba(0,0,0,0.12);
}

.chart-title {
    font-size: 15px !important;
    font-weight: 650 !important;
    color: #EAF1FA !important;
    margin-bottom: 2px;
}

.chart-subtitle {
    font-size: 11px !important;
    color: #A4B3C8 !important;
    margin-bottom: 2px;
}

/* REPORT AND DATA TABLES */

[data-testid="stDataFrame"] {
    border-radius: 9px;
}

.report-card {
    background: linear-gradient(
        120deg,
        #142237,
        #111B2D
    );
    border-color: #293C55;
    border-left-color: #2DD4BF;
}

.footer {
    color: #8192A8;
}

/* RESPONSIVE DESIGN */

@media (max-width: 1100px) {

    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0,1fr));
    }

}

@media (max-width: 600px) {

    .kpi-grid {
        grid-template-columns: 1fr;
    }

    .block-container {
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }

    .hero h1 {
        font-size: 21px !important;
    }

}




/* RAG EVALUATION LABELS */

.kpi-label {
    white-space: normal !important;
    overflow-wrap: anywhere;
    line-height: 1.4;
    min-width: 0;
}

.kpi-icon {
    flex-shrink: 0;
}

.kpi-top {
    align-items: flex-start;
}

.kpi-description {
    line-height: 1.45;
    white-space: normal;
}

.kpi-card {
    height: auto;
}


</style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# UI COMPONENTS
# ============================================================

def hero():

    st.markdown(
        """
<div class="hero">
    <div class="hero-top">
        <div class="eyebrow">
            FRAUD INTELLIGENCE PLATFORM
        </div>
        <div class="hero-mode">
            Synthetic research workspace
        </div>
    </div>
    <h1>AI Fraud Investigation Assistant</h1>
    <p>
        Explainable Card Payment Analysis with Hybrid RAG
    </p>
</div>
        """,
        unsafe_allow_html=True,
    )


def kpi_cards(cards):

    html = '<div class="kpi-grid">'

    for label, value, color, icon, description, progress in cards:

        if progress is None:

            accent = (
                f'<div class="kpi-accent" '
                f'style="background:{color}"></div>'
            )

        else:

            progress = max(0, min(100, float(progress)))

            accent = (
                '<div class="kpi-track">'
                f'<div class="kpi-fill" style="'
                f'width:{progress:.2f}%;'
                f'background:{color}"></div></div>'
            )

        html += (
            '<div class="kpi-card">'
            '<div class="kpi-top">'
            f'<span class="kpi-label">{escape(str(label))}</span>'
            f'<span class="kpi-icon" style="color:{color}">'
            f'{escape(str(icon))}</span>'
            '</div>'
            f'<div class="kpi-value" style="color:{color}">'
            f'{escape(str(value))}</div>'
            f'<div class="kpi-description">'
            f'{escape(str(description))}</div>'
            f'{accent}</div>'
        )

    html += "</div>"

    st.markdown(html, unsafe_allow_html=True)


def chart_heading(title, subtitle=""):

    st.markdown(
        f'<div class="chart-title">{escape(title)}</div>'
        f'<div class="chart-subtitle">{escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def change_page(page):

    st.session_state["active_page"] = page


def show_sidebar(case_ids, errors):

    pages = [
        ("▦", "Overview Dashboard"),
        ("▱", "Transaction Analysis"),
        ("▥", "SHAP Explainability"),
        ("◉", "Historical Cases"),
        ("▤", "Knowledge RAG"),
        ("▧", "Investigation Report"),
        ("M", "Model Performance"),
        ("AI", "RAG & AI Evaluation"),
    ]

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview Dashboard"

    with st.sidebar:

        st.markdown(
            """
<div class="brand">
    <div class="brand-icon">◈</div>
    <div>
        <div class="brand-name">FRAUD AI</div>
        <div class="brand-subtitle">INTELLIGENCE PLATFORM</div>
    </div>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="nav-label">WORKSPACE</div>',
            unsafe_allow_html=True,
        )

        material_icons = {
            "Overview Dashboard": ":material/dashboard:",
            "Transaction Analysis": ":material/credit_card:",
            "SHAP Explainability": ":material/bar_chart:",
            "Historical Cases": ":material/history:",
            "Knowledge RAG": ":material/menu_book:",
            "Investigation Report": ":material/description:",
            "Model Performance": ":material/analytics:",
            "RAG & AI Evaluation": ":material/fact_check:",
        }

        supports_icons = (
            "icon" in inspect.signature(st.button).parameters
        )

        for index, (symbol, label) in enumerate(pages):

            active = (
                st.session_state["active_page"] == label
            )

            st.button(
                label if supports_icons else f"{symbol}  {label}",
                **(
                    {"icon": material_icons[label]}
                    if supports_icons else {}
                ),
                key=f"navigation_{index}",
                type="primary" if active else "secondary",
                use_container_width=True,
                on_click=change_page,
                args=(label,),
            )

        st.divider()

        st.markdown(
            '<div class="nav-label">INVESTIGATION CASE</div>',
            unsafe_allow_html=True,
        )

        selected_case = st.selectbox(
            "Select investigation case",
            case_ids,
            label_visibility="collapsed",
        )

        st.caption(f"{len(case_ids)} validated cases")

        if errors:

            st.warning(
                f"{len(errors)} invalid case(s) excluded"
            )

            with st.expander("Validation details"):

                for error in errors:
                    st.write(error)

        st.divider()

        st.markdown(
            '<div class="nav-label">ARCHITECTURE</div>',
            unsafe_allow_html=True,
        )

        architecture = [
            "XGBoost Classification",
            "SHAP Explainability",
            "Historical FAISS",
            "Hybrid Knowledge RAG",
            "Qwen3-8B",
            "Armenian Report Renderer",
        ]

        for item in architecture:

            st.markdown(
                f'<div class="architecture">'
                f'{escape(item)}</div>',
                unsafe_allow_html=True,
            )

        st.divider()

        st.markdown(
            """
<div class="mode-card">
    <div class="mode-title">● Research prototype</div>
    Precomputed synthetic evidence<br>
    Human review required
</div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"], selected_case


# ============================================================
# DATA VALIDATION
# ============================================================

def load_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_case(case_id):

    context_path = CONTEXT_DIR / f"{case_id}.json"
    report_path = REPORT_DIR / f"{case_id}_report.json"

    context = load_json(context_path)
    report = load_json(report_path)

    if context["case_id"] != case_id:
        raise ValueError("Context case ID mismatch")

    if report["case_id"] != case_id:
        raise ValueError("Report case ID mismatch")

    if report["context_sha256"] != file_hash(context_path):
        raise ValueError("Context integrity check failed")

    if report["model_prediction"] != context["model_prediction"]:
        raise ValueError("Model prediction mismatch")

    if report.get("report_method") != (
        "llm_selection_armenian_template"
    ):
        raise ValueError("Unexpected report method")

    if report.get("human_review_required") is not True:
        raise ValueError("Human review requirement missing")

    return context, report


def format_number(value, digits=4):

    if value is None:
        return "Unavailable"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"

    return str(value)


def numeric(value):

    try:

        number = float(value)

        if math.isfinite(number):
            return number

    except (TypeError, ValueError):

        pass

    return None


def load_portfolio():

    rows = []
    valid_cases = {}
    errors = []

    case_ids = sorted(
        path.name.replace("_report.json", "")
        for path in REPORT_DIR.glob("CASE-*_report.json")
        if (
            CONTEXT_DIR
            / path.name.replace("_report.json", ".json")
        ).is_file()
    )

    for case_id in case_ids:

        try:

            context, report = load_case(case_id)

            model = context["model_prediction"]
            tx = context["transaction"]

            score = numeric(model["fraud_score"])
            threshold = numeric(model["threshold"])
            margin = numeric(model["score_margin"])

            if None in (score, threshold, margin):
                raise ValueError("Invalid model values")

            if model["prediction"] not in (0, 1):
                raise ValueError("Invalid model decision")

            rows.append({
                "Case ID": case_id,
                "Amount": numeric(tx.get("amount")),
                "Category": str(
                    tx.get("category") or "Unknown"
                ),
                "Score": score,
                "Threshold": threshold,
                "Margin": margin,
                "Decision": (
                    "Flagged"
                    if model["prediction"] == 1
                    else "Not flagged"
                ),
            })

            valid_cases[case_id] = (context, report)

        except Exception as error:

            errors.append(f"{case_id}: {error}")

    return pd.DataFrame(rows), valid_cases, errors


# ============================================================
# PLOTLY DESIGN SYSTEM
# ============================================================

def render_chart(fig, key, height=270, legend=False):

    fig.update_layout(
        height=height,
        autosize=True,

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            family="Arial, sans-serif",
            size=11,
            color=MUTED,
        ),

        margin=dict(
            l=12,
            r=15,
            t=12,
            b=30,
        ),

        showlegend=legend,

        legend=dict(
            orientation="h",
            x=0,
            y=-0.22,
            font=dict(
                size=11,
                color=TEXT,
            ),
        ),

        hoverlabel=dict(
            bgcolor="#18283E",
            bordercolor="#34465D",
            font_color="#F1F5F9",
            font_size=12,
        ),

        dragmode="zoom",

        transition=dict(duration=300),
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#25354A",
        gridwidth=1,
        zerolinecolor="#53647A",
        showline=False,
        automargin=True,
        tickfont=dict(size=10, color="#A8B6CA"),
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#25354A",
        gridwidth=1,
        zerolinecolor="#53647A",
        showline=False,
        automargin=True,
        tickfont=dict(size=10, color="#A8B6CA"),
    )

    st.plotly_chart(
        fig,
        key=key,
        use_container_width=True,
        theme=None,
        config={
            "displaylogo": False,
            "displayModeBar": "hover",
            "scrollZoom": False,
            "responsive": True,
        },
    )


def donut(
    labels,
    values,
    palette,
    center_label,
    key,
    height=250,
):

    total = sum(values)

    if total <= 0:

        st.info("No data available.")
        return

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,

            hole=0.76,
            sort=False,

            marker=dict(
                colors=palette,
                line=dict(
                    color=SURFACE,
                    width=3,
                ),
            ),

            textinfo="none",

            hovertemplate=(
                "%{label}<br>"
                "Count: %{value}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            ),
        )
    )

    fig.add_annotation(
        text=(
            f"<b>{total:,}</b><br>"
            f"<span style='font-size:10px'>"
            f"{escape(center_label)}</span>"
        ),
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(
            size=26,
            color=TEXT,
        ),
    )

    render_chart(
        fig,
        key,
        height=height,
        legend=True,
    )


def horizontal_bars(
    labels,
    values,
    palette,
    key,
    title="",
    height=250,
    integer=False,
):

    fig = go.Figure(
        go.Bar(
            x=list(values),
            y=list(labels),
            orientation="h",

            marker=dict(
                color=palette,
                line=dict(width=0),
            ),

            width=0.40,

            hovertemplate=(
                "%{y}<br>"
                "%{x:.6g}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        bargap=0.45,
    )

    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
    )

    fig.update_xaxes(
        title=title,
    )

    if integer:

        fig.update_xaxes(
            dtick=1,
            tickformat="d",
            rangemode="tozero",
        )

    render_chart(
        fig,
        key,
        height=height,
    )


# ============================================================
# OVERVIEW DASHBOARD
# ============================================================

def show_overview(df):

    st.header("Risk Analytics Dashboard")

    st.caption(
        "Analysis of available validated investigation cases"
    )

    total = len(df)

    flagged = int(
        (df["Decision"] == "Flagged").sum()
    )

    not_flagged = total - flagged

    share = flagged / total * 100

    kpi_cards([

        (
            "Validated cases",
            f"{total:02d}",
            BLUE,
            "▦",
            "Available investigations",
            None,
        ),

        (
            "Flagged cases",
            f"{flagged:02d}",
            RED,
            "!",
            f"{share:.1f}% of validated cases",
            share,
        ),

        (
            "Not flagged",
            f"{not_flagged:02d}",
            TEAL,
            "✓",
            f"{100-share:.1f}% of validated cases",
            100-share,
        ),

        (
            "Flagged share",
            f"{share:.1f}%",
            PURPLE,
            "%",
            "Model classification share",
            share,
        ),

    ])

    # --------------------------------------------------------
    # AREA CHART AND DONUT
    # --------------------------------------------------------

    left, right = st.columns([1.65, 1])

    with left:

        with st.container(border=True):

            chart_heading(
                "Model Score Distribution",
                "Empirical cumulative distribution",
            )

            scores = sorted(df["Score"].tolist())

            x = [scores[0]] + scores

            y = [0] + [
                (i + 1) / len(scores) * 100
                for i in range(len(scores))
            ]

            trace = go.Scatter(
                x=x,
                y=y,
                mode="lines+markers",
                line=dict(
                    color=TEAL,
                    width=2.8,
                    shape="hv",
                ),
                marker=dict(
                    color=TEAL,
                    size=5,
                ),
                fill="tozeroy",
                fillcolor="rgba(45,212,191,0.15)",
                hovertemplate=(
                    "Model score: %{x:.6f}<br>"
                    "Cumulative share: %{y:.1f}%"
                    "<extra></extra>"
                ),
            )

            try:

                trace.update(
                    fillgradient=dict(
                        type="vertical",
                        colorscale=[
                            [0, "rgba(45,212,191,0.02)"],
                            [1, "rgba(45,212,191,0.40)"],
                        ],
                    )
                )

            except ValueError:

                pass

            glow = go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(
                    color="rgba(45,212,191,0.11)",
                    width=9,
                    shape="hv",
                ),
                hoverinfo="skip",
                showlegend=False,
            )

            fig = go.Figure([glow, trace])

            fig.update_yaxes(
                range=[0, 105],
                ticksuffix="%",
                title="Cases at or below score",
            )

            fig.update_xaxes(
                title="Model score",
            )

            if min(scores) >= 0 and max(scores) <= 1:

                fig.update_xaxes(
                    range=[0, 1.03],
                )

            render_chart(
                fig,
                "overview_area",
                height=225,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Classification Overview",
                "Model decisions across cases",
            )

            donut(
                ["Flagged", "Not flagged"],
                [flagged, not_flagged],
                [RED, TEAL],
                "Validated cases",
                "overview_donut",
                height=225,
            )

    # --------------------------------------------------------
    # TRANSACTION AMOUNT SCATTER
    # --------------------------------------------------------

    left, right = st.columns([1.65, 1])

    with left:

        with st.container(border=True):

            chart_heading(
                "Transaction Amount vs. Model Score",
                "Transaction value and model output",
            )

            data = df.dropna(
                subset=["Amount"]
            )

            if data.empty:

                st.info("Transaction amounts unavailable.")

            else:

                fig = go.Figure()

                for decision, color in DECISION_COLORS.items():

                    group = data[
                        data["Decision"] == decision
                    ]

                    if group.empty:
                        continue

                    fig.add_trace(
                        go.Scatter(
                            x=group["Amount"],
                            y=group["Score"],
                            mode="markers",
                            name=decision,

                            customdata=group[
                                ["Case ID", "Category"]
                            ].values,

                            marker=dict(
                                color=color,
                                size=12,
                                opacity=0.9,
                                line=dict(
                                    color=BG,
                                    width=1.5,
                                ),
                            ),

                            hovertemplate=(
                                "%{customdata[0]}<br>"
                                "%{customdata[1]}<br>"
                                "Amount: $%{x:,.2f}<br>"
                                "Score: %{y:.6f}"
                                "<extra></extra>"
                            ),
                        )
                    )

                if df["Threshold"].nunique() == 1:

                    threshold = df["Threshold"].iloc[0]

                    fig.add_hline(
                        y=threshold,
                        line_color=AMBER,
                        line_dash="dash",
                        line_width=1.5,
                    )

                    st.caption(
                        "Amber line: common decision threshold"
                    )

                fig.update_xaxes(
                    title="Transaction amount (USD)",
                    tickprefix="$",
                    rangemode="tozero",
                )

                fig.update_yaxes(
                    title="Model score",
                    rangemode="tozero",
                )

                render_chart(
                    fig,
                    "overview_scatter",
                    height=245,
                    legend=True,
                )

    # --------------------------------------------------------
    # MERCHANT CATEGORIES
    # --------------------------------------------------------

    with right:

        with st.container(border=True):

            chart_heading(
                "Transaction Categories",
                "Investigated cases by merchant category",
            )

            counts = (
                df.groupby(["Category", "Decision"])
                .size()
                .unstack(fill_value=0)
            )

            fig = go.Figure()

            for decision, color in DECISION_COLORS.items():

                if decision not in counts.columns:
                    continue

                fig.add_trace(
                    go.Bar(
                        x=counts[decision],
                        y=counts.index,
                        name=decision,
                        orientation="h",
                        marker_color=color,
                        width=0.40,

                        hovertemplate=(
                            "%{y}<br>"
                            "Cases: %{x}"
                            "<extra></extra>"
                        ),
                    )
                )

            fig.update_layout(
                barmode="stack",
                bargap=0.5,
            )

            fig.update_xaxes(
                title="Cases",
                dtick=1,
                tickformat="d",
                rangemode="tozero",
            )

            render_chart(
                fig,
                "overview_categories",
                height=max(245, len(counts)*28),
                legend=True,
            )

    # --------------------------------------------------------
    # HISTOGRAM AND DECISION MARGIN
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Score Frequency",
                "Histogram of available model scores",
            )

            fig = go.Figure()

            for decision, color in DECISION_COLORS.items():

                group = df[
                    df["Decision"] == decision
                ]

                if group.empty:
                    continue

                fig.add_trace(
                    go.Histogram(
                        x=group["Score"],
                        name=decision,
                        marker_color=color,
                        opacity=0.9,
                        nbinsx=10,
                        bingroup="score",
                    )
                )

            fig.update_layout(
                barmode="stack",
                bargap=0.18,
            )

            fig.update_xaxes(title="Model score")

            fig.update_yaxes(
                title="Cases",
                dtick=1,
                tickformat="d",
            )

            render_chart(
                fig,
                "overview_histogram",
                height=220,
                legend=True,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Decision Margin",
                "Model score relative to decision threshold",
            )

            margins = df.sort_values(
                "Margin",
                ascending=False,
            )

            horizontal_bars(
                margins["Case ID"],
                margins["Margin"],
                [
                    DECISION_COLORS[d]
                    for d in margins["Decision"]
                ],
                "overview_margin",
                title="Score margin",
                height=max(220, len(margins)*25),
            )

    # --------------------------------------------------------
    # INVESTIGATION TABLE
    # --------------------------------------------------------

    with st.container(border=True):

        st.subheader("Investigation Cases")

        a, b = st.columns([2, 1])

        with a:

            search = st.text_input(
                "Search cases",
                placeholder="Search by case ID or category",
                label_visibility="collapsed",
            )

        with b:

            decision_filter = st.selectbox(
                "Filter decision",
                ["All cases", "Flagged", "Not flagged"],
                label_visibility="collapsed",
            )

        filtered = df.copy()

        if search:

            mask = (
                filtered["Case ID"].str.contains(
                    search,
                    case=False,
                    regex=False,
                )
                |
                filtered["Category"].str.contains(
                    search,
                    case=False,
                    regex=False,
                )
            )

            filtered = filtered[mask]

        if decision_filter != "All cases":

            filtered = filtered[
                filtered["Decision"] == decision_filter
            ]

        filtered = filtered.sort_values(
            "Score",
            ascending=False,
        )

        st.dataframe(
            filtered,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Amount": st.column_config.NumberColumn(
                    "Amount",
                    format="$%.2f",
                ),
                "Score": st.column_config.NumberColumn(
                    "Model score",
                    format="%.6f",
                ),
                "Threshold": st.column_config.NumberColumn(
                    "Threshold",
                    format="%.6f",
                ),
                "Margin": st.column_config.NumberColumn(
                    "Score margin",
                    format="%.6f",
                ),
            },
        )

    st.caption(
        "Statistics describe only the validated synthetic "
        "investigation cases, not the entire dataset. "
        "Model scores are not calibrated fraud probabilities."
    )


# ============================================================
# SELECTED CASE OVERVIEW
# ============================================================

def show_case_header(context):

    model = context["model_prediction"]
    tx = context["transaction"]

    st.header(context["case_id"])

    flagged = model["prediction"] == 1

    color = RED if flagged else TEAL

    if flagged:

        title = "FLAGGED TRANSACTION"

        description = (
            "Մոդելը գործարքը դասակարգել է որպես կասկածելի։"
        )

    else:

        title = "NOT FLAGGED"

        description = (
            "Մոդելը գործարքը չի դասակարգել որպես կասկածելի։"
        )

    st.markdown(
        f"""
<div class="case-status" style="
    background:{color}12;
    border:1px solid {color}45;
    border-left:3px solid {color};
    color:{color};
">
    <b>{title}</b><br>
    {description}
</div>
        """,
        unsafe_allow_html=True,
    )

    amount = numeric(tx.get("amount"))

    score = float(model["fraud_score"])
    threshold = float(model["threshold"])
    margin = float(model["score_margin"])

    kpi_cards([

        (
            "Transaction amount",
            f"${amount:,.2f}" if amount is not None else "N/A",
            BLUE,
            "$",
            "Selected transaction",
            None,
        ),

        (
            "Model score",
            f"{score:.6f}",
            color,
            "◈",
            "Uncalibrated model output",
            None,
        ),

        (
            "Decision threshold",
            f"{threshold:.6f}",
            PURPLE,
            "◇",
            "Classification threshold",
            None,
        ),

        (
            "Score margin",
            f"{margin:+.6f}",
            color,
            "±",
            "Score minus threshold",
            None,
        ),

    ])

    st.caption(
        "Model score is not a calibrated fraud probability. "
        "Human review is required."
    )


# ============================================================
# TRANSACTION ANALYSIS
# ============================================================

def show_transaction(context):

    transaction = context["transaction"]
    behavior = context["behavioral_context"]

    st.header("Transaction Intelligence")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Transaction Information")

            frame = pd.DataFrame([
                {
                    "Field": key.replace("_", " ").title(),
                    "Value": format_number(value),
                }
                for key, value in transaction.items()
            ])

            st.dataframe(
                frame,
                hide_index=True,
                use_container_width=True,
            )

    with right:

        with st.container(border=True):

            st.subheader("Behavioral Context")

            frame = pd.DataFrame([
                {
                    "Feature": FEATURE_NAMES.get(
                        key,
                        key.replace("_", " ").title(),
                    ),
                    "Value": format_number(value),
                }
                for key, value in behavior.items()
            ])

            st.dataframe(
                frame,
                hide_index=True,
                use_container_width=True,
            )

    left, right = st.columns(2)

    charts = [

        (
            left,
            "Card Activity",
            "Transaction count in overlapping time windows",
            [
                ("tx_count_last_1h", "1 hour"),
                ("tx_count_last_24h", "24 hours"),
                ("tx_count_last_7d", "7 days"),
            ],
            TEAL,
            "transaction_activity",
            "Transactions",
        ),

        (
            right,
            "Historical Spending",
            "Spending in overlapping time windows",
            [
                ("amount_sum_last_1h", "1 hour"),
                ("amount_sum_last_24h", "24 hours"),
                ("amount_sum_last_7d", "7 days"),
            ],
            BLUE,
            "transaction_spending",
            "Amount (USD)",
        ),

    ]

    for col, title, subtitle, fields, color, key, axis in charts:

        rows = []

        for field, label in fields:

            value = numeric(behavior.get(field))

            if value is not None:

                rows.append((label, value))

        with col:

            with st.container(border=True):

                chart_heading(title, subtitle)

                if not rows:

                    st.info("Required features unavailable.")
                    continue

                fig = go.Figure(
                    go.Bar(
                        x=[row[0] for row in rows],
                        y=[row[1] for row in rows],

                        marker_color=color,
                        width=0.35,

                        hovertemplate=(
                            "%{x}<br>%{y:,.2f}"
                            "<extra></extra>"
                        ),
                    )
                )

                fig.update_yaxes(
                    title=axis,
                    rangemode="tozero",
                )

                if key == "transaction_activity":

                    fig.update_yaxes(
                        dtick=1,
                        tickformat="d",
                    )

                render_chart(
                    fig,
                    key,
                    height=250,
                )


# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

def get_shap_dataframe(context):

    rows = []

    for group in [
        "risk_indicators",
        "score_reducing_indicators",
    ]:

        for item in context["shap_evidence"][group]:

            value = numeric(item["shap_value"])

            if value is None:
                continue

            direction = (
                "Risk increasing"
                if value > 0
                else "Score reducing"
                if value < 0
                else "Neutral"
            )

            rows.append({

                "Feature": FEATURE_NAMES.get(
                    item["feature"],
                    item["feature"],
                ),

                "Feature code": item["feature"],

                "Feature value": item.get("feature_value"),

                "SHAP": value,

                "Direction": direction,

            })

    return pd.DataFrame(rows)


def show_shap(context):

    st.header("Model Explainability")

    frame = get_shap_dataframe(context)

    if frame.empty:

        st.info("No approved SHAP indicators available.")
        return

    a, b, c = st.columns(3)

    a.metric(
        "Available indicators",
        len(frame),
    )

    b.metric(
        "Score increasing",
        int((frame["SHAP"] > 0).sum()),
    )

    c.metric(
        "Score reducing",
        int((frame["SHAP"] < 0).sum()),
    )

    plot_data = (
        frame.groupby(
            ["Feature", "Feature code"],
            as_index=False,
        )["SHAP"].sum()
    )

    plot_data["Label"] = (
        plot_data["Feature"]
        + " ("
        + plot_data["Feature code"]
        + ")"
    )

    plot_data = plot_data.sort_values(
        "SHAP",
        ascending=False,
    )

    with st.container(border=True):

        chart_heading(
            "SHAP Risk Drivers",
            "Signed contributions to the raw model output",
        )

        horizontal_bars(
            plot_data["Label"],
            plot_data["SHAP"],
            [
                RED if value > 0
                else TEAL if value < 0
                else MUTED
                for value in plot_data["SHAP"]
            ],
            "shap_contributions",
            title="SHAP contribution (log-odds)",
            height=max(260, len(plot_data)*37),
        )

        st.caption(
            "Coral = score increasing · "
            "Teal = score reducing"
        )

    with st.container(border=True):

        chart_heading(
            "Contribution Magnitude",
            "Absolute SHAP contribution by available feature",
        )

        magnitude = plot_data.copy()

        magnitude["Magnitude"] = magnitude["SHAP"].abs()

        magnitude = magnitude.sort_values(
            "Magnitude",
            ascending=False,
        )

        horizontal_bars(
            magnitude["Label"],
            magnitude["Magnitude"],
            BLUE,
            "shap_magnitude",
            title="Absolute SHAP contribution",
            height=max(240, len(magnitude)*31),
        )

    with st.container(border=True):

        st.subheader("Detailed SHAP Evidence")

        st.dataframe(
            frame.sort_values("SHAP", ascending=False),
            hide_index=True,
            use_container_width=True,
        )

    st.info(
        "SHAP արժեքները ներկայացված են log-odds սանդղակով։ "
        "Դրանք չեն հանդիսանում պատճառահետևանքային "
        "ապացույցներ կամ գլոբալ feature importance։"
    )


# ============================================================
# HISTORICAL CASES
# ============================================================

def show_historical(context):

    st.header("Historical Transaction Intelligence")

    historical = context[
        "historical_evidence"
    ]["cases"]

    rows = []

    for item in historical:

        features = item["features"]

        raw_label = item["historical_label"]

        chart_label = (
            raw_label
            if raw_label in HISTORY_COLORS
            else "unknown"
        )

        rows.append({

            "Reference": item["reference_id"],

            "Synthetic label": raw_label,

            "Chart label": chart_label,

            "Distance": numeric(
                item.get("euclidean_distance")
            ),

            "Amount": numeric(
                features.get(
                    "amt",
                    features.get("amount"),
                )
            ),

            "Hour": features.get("hour"),

            "Category": features.get("category"),

            "Retrieval groups": ", ".join(
                f"{group['group']} #{group['rank']}"
                for group in item["retrieval_groups"]
            ),

        })

    if not rows:

        st.info("No historical candidates available.")
        return

    frame = pd.DataFrame(rows)

    fraud = int(
        (frame["Chart label"] == "fraud").sum()
    )

    legitimate = int(
        (frame["Chart label"] == "legitimate").sum()
    )

    unknown = len(frame) - fraud - legitimate

    kpi_cards([

        (
            "Retrieved cases",
            len(frame),
            BLUE,
            "▦",
            "Historical candidates",
            None,
        ),

        (
            "Synthetic fraud",
            fraud,
            RED,
            "!",
            "Retrieved fraud labels",
            fraud / len(frame) * 100,
        ),

        (
            "Synthetic legitimate",
            legitimate,
            TEAL,
            "✓",
            "Retrieved legitimate labels",
            legitimate / len(frame) * 100,
        ),

        (
            "Unknown",
            unknown,
            PURPLE,
            "?",
            "Other or unknown labels",
            unknown / len(frame) * 100,
        ),

    ])

    left, right = st.columns([1, 1.5])

    with left:

        with st.container(border=True):

            chart_heading(
                "Historical Labels",
                "Distribution of retrieved synthetic labels",
            )

            donut(
                ["fraud", "legitimate", "unknown"],
                [fraud, legitimate, unknown],
                [RED, TEAL, MUTED],
                "Historical cases",
                "history_donut",
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Historical Similarity",
                "Lower L2 distance indicates greater similarity",
            )

            distances = frame.dropna(
                subset=["Distance"]
            ).sort_values("Distance")

            if distances.empty:

                st.info("Distance data unavailable.")

            else:

                horizontal_bars(
                    distances["Reference"],
                    distances["Distance"],
                    [
                        HISTORY_COLORS[label]
                        for label in distances["Chart label"]
                    ],
                    "history_distance",
                    title="L2 distance",
                    height=max(250, len(distances)*30),
                )

    with st.container(border=True):

        chart_heading(
            "Historical Amount vs. Similarity",
            "Comparison of retrieved historical candidates",
        )

        data = frame.dropna(
            subset=["Amount", "Distance"]
        )

        if data.empty:

            st.info("Insufficient numerical historical data.")

        else:

            fig = go.Figure()

            for label, color in HISTORY_COLORS.items():

                group = data[
                    data["Chart label"] == label
                ]

                if group.empty:
                    continue

                fig.add_trace(
                    go.Scatter(
                        x=group["Amount"],
                        y=group["Distance"],
                        name=label,
                        mode="markers",

                        text=group["Reference"],

                        marker=dict(
                            color=color,
                            size=12,
                            opacity=0.9,
                        ),

                        hovertemplate=(
                            "%{text}<br>"
                            "Amount: $%{x:,.2f}<br>"
                            "Distance: %{y:.6f}"
                            "<extra></extra>"
                        ),
                    )
                )

            selected_amount = numeric(
                context["transaction"].get("amount")
            )

            if selected_amount is not None:

                fig.add_vline(
                    x=selected_amount,
                    line_dash="dash",
                    line_color=AMBER,
                )

                st.caption(
                    "Amber line: selected transaction amount"
                )

            fig.update_xaxes(
                title="Transaction amount (USD)",
                tickprefix="$",
                rangemode="tozero",
            )

            fig.update_yaxes(
                title="L2 distance",
                rangemode="tozero",
            )

            render_chart(
                fig,
                "history_scatter",
                height=300,
                legend=True,
            )

    with st.container(border=True):

        st.subheader("Retrieved Historical Cases")

        st.dataframe(
            frame.drop(columns=["Chart label"])
            .sort_values("Distance"),
            hide_index=True,
            use_container_width=True,
        )

    for item in historical:

        with st.expander(
            f"{item['reference_id']} — Features"
        ):

            st.json(item["features"])

    st.warning(
        "Պատմական գործարքների նմանությունը չի հաստատում "
        "ընթացիկ գործարքի իրական կարգավիճակը կամ "
        "քարտապանի ինքնությունը։"
    )


# ============================================================
# KNOWLEDGE RAG
# ============================================================

def show_knowledge(context, report):

    st.header("Knowledge Intelligence")

    retrieval = context["retrieval_status"]
    documents = context["knowledge_evidence"]

    accepted = int(retrieval["accepted_queries"])
    rejected = int(retrieval["rejected_queries"])

    used = set(report["used_references"])

    cited = sum(
        document["document_id"] in used
        for document in documents
    )

    total_queries = accepted + rejected

    kpi_cards([

        (
            "Accepted queries",
            accepted,
            TEAL,
            "✓",
            "Accepted retrieval queries",
            accepted / total_queries * 100
            if total_queries else None,
        ),

        (
            "Rejected queries",
            rejected,
            RED,
            "×",
            "Rejected retrieval queries",
            rejected / total_queries * 100
            if total_queries else None,
        ),

        (
            "Context documents",
            len(documents),
            BLUE,
            "▤",
            "Retrieved knowledge evidence",
            None,
        ),

        (
            "Cited documents",
            cited,
            PURPLE,
            "◈",
            "Referenced in the report",
            cited / len(documents) * 100
            if documents else None,
        ),

    ])

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Query Retrieval Status",
                "Accepted and rejected queries",
            )

            donut(
                ["Accepted", "Rejected"],
                [accepted, rejected],
                [TEAL, RED],
                "Total queries",
                "knowledge_queries",
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Document Usage",
                "Retrieved documents cited in report",
            )

            donut(
                ["Cited", "Not cited"],
                [cited, len(documents)-cited],
                [BLUE, "#475569"],
                "Documents",
                "knowledge_usage",
            )

    rows = []

    for document in documents:

        similarity = numeric(
            document.get("max_dense_score")
        )

        if similarity is None:
            continue

        rows.append({
            "Document": document["document_id"],
            "Similarity": similarity,
            "Cited": document["document_id"] in used,
        })

    if rows:

        frame = pd.DataFrame(rows).sort_values(
            "Similarity",
            ascending=False,
        )

        with st.container(border=True):

            chart_heading(
                "Document Similarity Scores",
                "Maximum dense retrieval score",
            )

            horizontal_bars(
                frame["Document"],
                frame["Similarity"],
                [
                    TEAL if value else PURPLE
                    for value in frame["Cited"]
                ],
                "knowledge_similarity",
                title="Dense similarity score",
                height=max(240, len(frame)*32),
            )

            st.caption(
                "Teal = cited · Purple = retrieved context"
            )

    with st.container(border=True):

        st.subheader("Retrieval Queries")

        st.dataframe(
            pd.DataFrame(retrieval["queries"]),
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Knowledge Sources")

    for document in documents:

        doc_id = document["document_id"]

        status = (
            "Cited in report"
            if doc_id in used
            else "Retrieved context"
        )

        with st.expander(
            f"{doc_id} | {document['title']} | {status}"
        ):

            st.write(document["content"])

            st.caption(
                "Dense similarity: "
                + format_number(
                    document.get("max_dense_score")
                )
            )

            if document.get("source_url"):

                st.write(document["source_url"])

            if document.get("limitations"):

                st.write("Limitations")
                st.write(document["limitations"])

    with st.expander(
        "Mandatory Privacy Policy — PB-012"
    ):

        st.write(
            context["mandatory_privacy_policy"]["content"]
        )

    st.caption(
        "Retrieval does not establish factual relevance."
    )


# ============================================================
# PDF EXPORT
# ============================================================

def find_pdf_font():

    windows_dir = Path(
        os.environ.get("WINDIR", "C:/Windows")
    )

    candidates = [

        windows_dir / "Fonts/sylfaen.ttf",

        ROOT / "assets/fonts/NotoSansArmenian-Regular.ttf",

    ]

    for path in candidates:

        if path.is_file():

            pdfmetrics.registerFont(
                TTFont("ArmenianFont", str(path))
            )

            return path

    raise FileNotFoundError(
        "Armenian PDF font not found. "
        "Install Sylfaen or Noto Sans Armenian."
    )


def build_pdf(context, report):

    find_pdf_font()

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42,
        title=f"Investigation Report - {report['case_id']}",
    )

    styles = {

        "title": ParagraphStyle(
            "ReportTitle",
            fontName="ArmenianFont",
            fontSize=20,
            leading=28,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=14,
        ),

        "heading": ParagraphStyle(
            "SectionHeading",
            fontName="ArmenianFont",
            fontSize=13,
            leading=19,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=12,
            spaceAfter=8,
            keepWithNext=True,
        ),

        "body": ParagraphStyle(
            "Body",
            fontName="ArmenianFont",
            fontSize=10.5,
            leading=16,
            spaceAfter=7,
        ),

        "small": ParagraphStyle(
            "Small",
            fontName="ArmenianFont",
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#64748B"),
            spaceAfter=8,
        ),

    }

    story = []

    def add(text, style="body"):

        story.append(
            Paragraph(
                xml_escape(str(text)),
                styles[style],
            )
        )

    model = context["model_prediction"]
    transaction = context["transaction"]

    add(
        "Գործարքի հետաքննության հաշվետվություն",
        "title",
    )

    add("AI Fraud Investigation Assistant", "small")

    add(f"Գործի նույնացուցիչ՝ {report['case_id']}")

    add(
        "Կարգավիճակ՝ նախնական հաշվետվություն։ "
        "Պահանջվում է մասնագետի վերանայում։"
    )

    add("Գործարքի և մոդելի տվյալներ", "heading")

    amount = numeric(transaction.get("amount"))

    if amount is not None:

        add(
            f"Գործարքի գումար՝ {amount:,.2f} ԱՄՆ դոլար"
        )

    add(
        "Վաճառողի կատեգորիա՝ "
        + str(transaction.get("category", "Unavailable"))
    )

    decision = (
        "Կասկածելի է դասակարգվել"
        if model["prediction"] == 1
        else "Կասկածելի չի դասակարգվել"
    )

    add(f"Մոդելի որոշում՝ {decision}")

    add(
        f"Մոդելի գնահատական՝ "
        f"{float(model['fraud_score']):.8f}"
    )

    add(
        f"Որոշման շեմ՝ "
        f"{float(model['threshold']):.8f}"
    )

    add(
        "Մոդելի գնահատականը կալիբրացված "
        "խարդախության հավանականություն չէ։",
        "small",
    )

    sections = [

        ("summary", "Ամփոփ եզրակացություն"),

        ("findings", "Հիմնական դիտարկումներ"),

        ("recommended_checks", "Առաջարկվող ստուգումներ"),

    ]

    for key, title in sections:

        add(title, "heading")

        for index, item in enumerate(report[key], 1):

            add(f"{index}. {item['text']}")

            add(
                "Հղումներ՝ "
                + ", ".join(item["references"]),
                "small",
            )

    add("Պատմական համեմատություններ", "heading")

    historical = context["historical_evidence"]["cases"]

    add(
        f"Հասանելի համեմատական գործարքների "
        f"քանակ՝ {len(historical)}։"
    )

    for item in historical:

        label = {
            "fraud": "խարդախ",
            "legitimate": "ոչ խարդախ",
            "unknown": "անհայտ",
        }.get(
            item["historical_label"],
            "անհայտ",
        )

        distance = format_number(
            item.get("euclidean_distance")
        )

        add(
            f"{item['reference_id']} | "
            f"Սինթետիկ պիտակ՝ {label} | "
            f"L2 հեռավորություն՝ {distance}"
        )

    add(
        "Օգտագործված գիտելիքների աղբյուրներ",
        "heading",
    )

    for item in report["knowledge_sources"]:

        add(
            f"{item['document_id']} — "
            f"{item.get('title', '')}"
        )

        if item.get("source_url"):

            add(item["source_url"], "small")

        if item.get("source_pages"):

            add(
                f"Էջեր՝ {item['source_pages']}",
                "small",
            )

    add("Սահմանափակումներ", "heading")

    for limitation in report["limitations"]:

        add("- " + limitation)

    add("Գեներացման մեթոդ", "heading")

    add(
        "Qwen3-8B մոդելը ընտրել է նախապես "
        "վավերացված դիտարկումներն ու գործողությունները։ "
        "Հայերեն տեքստը կառուցվել է վերահսկվող "
        "մասնագիտական ձևանմուշներով։"
    )

    add(
        "Սինթետիկ տվյալների վրա կառուցված "
        "ուսումնական նախատիպ։",
        "small",
    )

    def footer(canvas, document):

        canvas.saveState()

        canvas.setFont("ArmenianFont", 8)

        canvas.setFillColor(
            colors.HexColor("#64748B")
        )

        canvas.drawString(
            42,
            24,
            f"AI Fraud Investigation Assistant | "
            f"{report['case_id']}",
        )

        canvas.drawRightString(
            A4[0]-42,
            24,
            str(document.page),
        )

        canvas.restoreState()

    pdf.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    return buffer.getvalue()


# ============================================================
# INVESTIGATION REPORT
# ============================================================

def show_report_section(report, key, title):

    st.subheader(title)

    for index, item in enumerate(report[key], 1):

        text = escape(str(item["text"]))

        references = escape(
            ", ".join(item["references"])
        )

        st.markdown(
            f"""
<div class="report-card">
    <b>{index}.</b> {text}
    <div class="report-ref">
        Հղումներ՝ {references}
    </div>
</div>
            """,
            unsafe_allow_html=True,
        )


def show_report(context, report, case_id):

    st.header(
        "Գործարքի հետաքննության հաշվետվություն"
    )

    st.caption(
        "Qwen3-8B evidence selection "
        "+ Armenian template rendering"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Summary statements",
        len(report["summary"]),
    )

    b.metric(
        "Findings",
        len(report["findings"]),
    )

    c.metric(
        "Recommended checks",
        len(report["recommended_checks"]),
    )

    st.warning(
        "Նախնական հաշվետվություն։ "
        "Պահանջվում է մասնագետի պարտադիր վերանայում։"
    )

    show_report_section(
        report,
        "summary",
        "Ամփոփ եզրակացություն",
    )

    show_report_section(
        report,
        "findings",
        "Հիմնական դիտարկումներ",
    )

    show_report_section(
        report,
        "recommended_checks",
        "Առաջարկվող ստուգումներ",
    )

    with st.expander(
        "Օգտագործված գիտելիքների աղբյուրներ"
    ):

        for item in report["knowledge_sources"]:

            st.write(
                f"{item['document_id']} — "
                f"{item.get('title', '')}"
            )

            if item.get("source_url"):

                st.write(item["source_url"])

            if item.get("source_pages"):

                st.caption(
                    f"Pages: {item['source_pages']}"
                )

    with st.expander(
        "Հաշվետվության սահմանափակումներ"
    ):

        for item in report["limitations"]:

            st.write("- " + item)

    with st.expander(
        "Report Generation Metadata"
    ):

        st.json(report["generation"])

    st.divider()

    st.subheader("Export Investigation Report")

    left, right = st.columns(2)

    with left:

        try:

            pdf_bytes = build_pdf(
                context,
                report,
            )

            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"{case_id}_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        except Exception as error:

            st.error(
                f"PDF export unavailable: {error}"
            )

    with right:

        st.download_button(
            label="Download JSON Report",
            data=json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8"),
            file_name=f"{case_id}_report.json",
            mime="application/json",
            use_container_width=True,
        )


# ============================================================
# MAIN APPLICATION
# ============================================================



# ============================================================
# MODEL_PERFORMANCE_DASHBOARD
# ============================================================

@st.cache_data(show_spinner=False)
def calculate_test_curves(file_path, modified_time):

    import numpy as np

    from sklearn.metrics import (
        precision_recall_curve,
        roc_curve,
        roc_auc_score,
        average_precision_score,
        confusion_matrix,
        auc,
    )

    predictions = pd.read_csv(
        file_path,
        usecols=[
            "actual_label",
            "fraud_score",
            "prediction",
        ],
    )

    if predictions.empty:
        raise ValueError("Prediction file is empty.")

    if predictions.isna().any().any():
        raise ValueError("Missing prediction values.")

    if not predictions["actual_label"].isin([0, 1]).all():
        raise ValueError("Invalid actual labels.")

    if not predictions["prediction"].isin([0, 1]).all():
        raise ValueError("Invalid predicted labels.")

    y = predictions["actual_label"].to_numpy()

    scores = predictions["fraud_score"].to_numpy()

    predicted = predictions["prediction"].to_numpy()

    if not np.isfinite(scores).all():
        raise ValueError("Invalid model scores.")

    if len(np.unique(y)) != 2:
        raise ValueError("Both classes are required.")

    precision, recall, _ = precision_recall_curve(
        y,
        scores,
    )

    fpr, tpr, _ = roc_curve(
        y,
        scores,
    )

    ap = average_precision_score(y, scores)

    pr_area = auc(recall, precision)

    roc_area = roc_auc_score(y, scores)

    matrix = confusion_matrix(
        y,
        predicted,
        labels=[0, 1],
    )

    def reduce_curve(x, y, max_points=6000):

        if len(x) <= max_points:
            return x, y

        indices = np.unique(
            np.linspace(
                0,
                len(x) - 1,
                max_points,
                dtype=int,
            )
        )

        return x[indices], y[indices]

    pr_x, pr_y = reduce_curve(
        recall[::-1],
        precision[::-1],
    )

    roc_x, roc_y = reduce_curve(
        fpr,
        tpr,
    )

    return {
        "recall": pr_x,
        "precision": pr_y,
        "fpr": roc_x,
        "tpr": roc_y,
        "ap": float(ap),
        "pr_area": float(pr_area),
        "roc_auc": float(roc_area),
        "matrix": matrix,
        "count": len(predictions),
        "prevalence": float(y.mean()),
        "positive_count": int(y.sum()),
    }


def performance_curve(
    x,
    y,
    color,
    name,
    x_title,
    y_title,
    key,
    baseline=None,
    diagonal=False,
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(
                color=color,
                width=8,
            ),
            opacity=0.08,
            hoverinfo="skip",
            showlegend=False,
        )
    )

    trace = go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=name,
        line=dict(
            color=color,
            width=2.6,
        ),
        fill="tozeroy",
        fillcolor=(
            "rgba(45,212,191,0.12)"
            if color == TEAL
            else "rgba(56,189,248,0.12)"
        ),
        hovertemplate=(
            x_title + ": %{x:.5f}<br>"
            + y_title + ": %{y:.5f}"
            + "<extra></extra>"
        ),
    )

    try:

        trace.update(
            fillgradient=dict(
                type="vertical",
                colorscale=[
                    [0, "rgba(45,212,191,0.01)"
                        if color == TEAL
                        else "rgba(56,189,248,0.01)"],
                    [1, "rgba(45,212,191,0.28)"
                        if color == TEAL
                        else "rgba(56,189,248,0.28)"],
                ],
            )
        )

    except ValueError:
        pass

    fig.add_trace(trace)

    if baseline is not None:

        fig.add_hline(
            y=baseline,
            line_dash="dash",
            line_color=MUTED,
            line_width=1.2,
        )

    if diagonal:

        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(
                    color=MUTED,
                    dash="dash",
                    width=1,
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_xaxes(
        title=x_title,
        range=[0, 1.01],
    )

    fig.update_yaxes(
        title=y_title,
        range=[0, 1.02],
    )

    render_chart(
        fig,
        key,
        height=300,
    )


def show_model_performance():

    evaluation_dir = ROOT / "results/test_evaluation"

    metrics_path = (
        evaluation_dir / "test_metrics.csv"
    )

    predictions_path = (
        evaluation_dir / "test_predictions.csv"
    )

    comparison_path = (
        evaluation_dir / "validation_vs_test.csv"
    )

    importance_path = (
        ROOT / "results/shap_v2/global_shap_importance.csv"
    )

    st.header("Model Performance")

    st.caption(
        "Final XGBoost V2 | Holdout test evaluation "
        "| Synthetic transaction dataset"
    )

    if not metrics_path.is_file():

        st.error("Test metrics file not found.")
        return

    try:

        metrics_frame = pd.read_csv(metrics_path)

        if len(metrics_frame) != 1:
            raise ValueError("Expected one test metrics row.")

        m = metrics_frame.iloc[0]

        required = [
            "PR_AUC",
            "ROC_AUC",
            "Precision",
            "Recall",
            "F1",
            "Amount_Recall",
            "Transactions",
            "Fraud",
            "TP",
            "TN",
            "FP",
            "FN",
            "FPR",
            "Alerts",
            "Total_Fraud_Amount",
            "Detected_Fraud_Amount",
            "Missed_Fraud_Amount",
            "Tiny_Amount_Recall",
            "Small_Amount_Recall",
            "Large_Amount_Recall",
            "Global_Threshold",
            "Small_Threshold",
            "Strategy",
        ]

        missing = [
            name for name in required
            if name not in metrics_frame.columns
        ]

        if missing:
            raise ValueError(
                "Missing metrics: " + ", ".join(missing)
            )

        if any(
            numeric(m[name]) is None
            for name in required
            if name != "Strategy"
        ):
            raise ValueError("Invalid metric values.")

    except Exception as error:

        st.error(f"Cannot load test metrics: {error}")
        return

    total = int(m["Transactions"])
    fraud = int(m["Fraud"])

    tp = int(m["TP"])
    tn = int(m["TN"])
    fp = int(m["FP"])
    fn = int(m["FN"])

    if (
        tp + tn + fp + fn != total
        or tp + fn != fraud
        or tp + fp != int(m["Alerts"])
    ):

        st.error("Stored test metrics failed consistency checks.")
        return

    # --------------------------------------------------------
    # PRIMARY MODEL METRICS
    # --------------------------------------------------------

    kpi_cards([

        (
            "PR-AUC",
            f"{m['PR_AUC']:.6f}",
            TEAL,
            "PR",
            "Stored test metric",
            float(m["PR_AUC"]) * 100,
        ),

        (
            "ROC-AUC",
            f"{m['ROC_AUC']:.6f}",
            BLUE,
            "ROC",
            "Class discrimination",
            float(m["ROC_AUC"]) * 100,
        ),

        (
            "Precision",
            f"{m['Precision']:.2%}",
            PURPLE,
            "%",
            "Correct alerts",
            float(m["Precision"]) * 100,
        ),

        (
            "Recall",
            f"{m['Recall']:.2%}",
            TEAL,
            "R",
            "Detected fraud cases",
            float(m["Recall"]) * 100,
        ),

        (
            "F1-score",
            f"{m['F1']:.2%}",
            BLUE,
            "F1",
            "Precision-recall balance",
            float(m["F1"]) * 100,
        ),

        (
            "Amount recall",
            f"{m['Amount_Recall']:.2%}",
            AMBER,
            "$",
            "Detected fraud amount share",
            float(m["Amount_Recall"]) * 100,
        ),

        (
            "Test transactions",
            f"{total:,}",
            BLUE,
            "#",
            "Holdout test dataset",
            None,
        ),

        (
            "False positive rate",
            f"{m['FPR']:.4%}",
            PURPLE,
            "FP",
            f"{fp:,} false alerts",
            None,
        ),

    ])

    # --------------------------------------------------------
    # PRECISION-RECALL AND ROC CURVES
    # --------------------------------------------------------

    curves = None

    if predictions_path.is_file():

        try:

            with st.spinner("Loading test evaluation curves..."):

                curves = calculate_test_curves(
                    str(predictions_path),
                    predictions_path.stat().st_mtime_ns,
                )

            expected_matrix = [
                [tn, fp],
                [fn, tp],
            ]

            if (
                curves["count"] != total
                or curves["matrix"].tolist() != expected_matrix
            ):

                st.error(
                    "Prediction file does not match stored "
                    "test metrics. Curves are excluded."
                )

                curves = None

        except Exception as error:

            st.warning(
                f"Evaluation curves unavailable: {error}"
            )

    else:

        st.warning("Test prediction file not found.")

    if curves is not None:

        stored_pr = float(m["PR_AUC"])
        stored_roc = float(m["ROC_AUC"])

        if abs(curves["ap"] - stored_pr) < 0.00001:

            pr_description = (
                f"Average precision: {curves['ap']:.6f}"
            )

        elif abs(curves["pr_area"] - stored_pr) < 0.00001:

            pr_description = (
                f"Trapezoidal PR-AUC: "
                f"{curves['pr_area']:.6f}"
            )

        else:

            pr_description = (
                f"Calculated AP: {curves['ap']:.6f}"
            )

            st.warning(
                "Calculated PR metrics differ from the "
                "stored PR-AUC. Verify the original method."
            )

        if abs(curves["roc_auc"] - stored_roc) > 0.00001:

            st.warning(
                "Calculated ROC-AUC differs from "
                "the stored metric."
            )

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                chart_heading(
                    "Precision-Recall Curve",
                    pr_description,
                )

                performance_curve(
                    curves["recall"],
                    curves["precision"],
                    TEAL,
                    "Precision-Recall",
                    "Recall",
                    "Precision",
                    "performance_pr",
                    baseline=curves["prevalence"],
                )

                st.caption(
                    "Dashed line: fraud prevalence baseline"
                )

        with right:

            with st.container(border=True):

                chart_heading(
                    "ROC Curve",
                    f"ROC-AUC: {curves['roc_auc']:.6f}",
                )

                performance_curve(
                    curves["fpr"],
                    curves["tpr"],
                    BLUE,
                    "ROC",
                    "False positive rate",
                    "True positive rate",
                    "performance_roc",
                    diagonal=True,
                )

                st.caption(
                    "Dashed line: random classifier baseline"
                )

        with st.expander("Curve calculation details"):

            st.write({
                "Average Precision": curves["ap"],
                "Trapezoidal PR-AUC": curves["pr_area"],
                "ROC-AUC": curves["roc_auc"],
                "Evaluated transactions": curves["count"],
                "Fraud prevalence": curves["prevalence"],
            })

            st.caption(
                "Metrics use all test predictions. "
                "Displayed curves may be downsampled "
                "for browser performance."
            )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    left, right = st.columns([1, 1.35])

    with left:

        with st.container(border=True):

            chart_heading(
                "Confusion Matrix",
                "Adaptive decision strategy",
            )

            fig = go.Figure(
                go.Heatmap(
                    z=[
                        [1, 0],
                        [0, 1],
                    ],
                    x=[
                        "Legitimate",
                        "Fraud",
                    ],
                    y=[
                        "Legitimate",
                        "Fraud",
                    ],
                    text=[
                        [
                            f"TN<br>{tn:,}",
                            f"FP<br>{fp:,}",
                        ],
                        [
                            f"FN<br>{fn:,}",
                            f"TP<br>{tp:,}",
                        ],
                    ],
                    texttemplate="%{text}",
                    textfont=dict(
                        size=19,
                        color=TEXT,
                    ),
                    customdata=[
                        [tn, fp],
                        [fn, tp],
                    ],
                    colorscale=[
                        [0, "#71354D"],
                        [1, "#17645F"],
                    ],
                    zmin=0,
                    zmax=1,
                    showscale=False,
                    xgap=5,
                    ygap=5,
                    hovertemplate=(
                        "Actual: %{y}<br>"
                        "Predicted: %{x}<br>"
                        "Transactions: %{customdata:,}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.update_xaxes(
                title="Predicted class",
                showgrid=False,
            )

            fig.update_yaxes(
                title="Actual class",
                autorange="reversed",
                showgrid=False,
            )

            render_chart(
                fig,
                "performance_matrix",
                height=310,
            )

            st.caption(
                "Teal = correct decisions | "
                "Coral = classification errors"
            )

    # --------------------------------------------------------
    # FRAUD AMOUNT DETECTION
    # --------------------------------------------------------

    with right:

        with st.container(border=True):

            chart_heading(
                "Fraud Amount Detection",
                "Detected and missed synthetic fraud amounts",
            )

            detected = float(
                m["Detected_Fraud_Amount"]
            )

            missed = float(
                m["Missed_Fraud_Amount"]
            )

            fraud_amount = float(
                m["Total_Fraud_Amount"]
            )

            st.metric(
                "Detected fraud amount",
                f"${detected:,.2f}",
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=[detected],
                    y=["Fraud amount"],
                    orientation="h",
                    name="Detected",
                    marker_color=TEAL,
                    width=0.30,
                    hovertemplate=(
                        "Detected: $%{x:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.add_trace(
                go.Bar(
                    x=[missed],
                    y=["Fraud amount"],
                    orientation="h",
                    name="Missed",
                    marker_color=RED,
                    width=0.30,
                    hovertemplate=(
                        "Missed: $%{x:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.update_layout(
                barmode="stack",
            )

            fig.update_xaxes(
                tickprefix="$",
                rangemode="tozero",
            )

            render_chart(
                fig,
                "performance_amount",
                height=145,
                legend=True,
            )

            a, b = st.columns(2)

            a.metric(
                "Total fraud amount",
                f"${fraud_amount:,.2f}",
            )

            b.metric(
                "Missed fraud amount",
                f"${missed:,.2f}",
            )

            st.caption(
                "Detected amounts do not represent "
                "confirmed savings or recovered funds."
            )

    # --------------------------------------------------------
    # VALIDATION VS TEST
    # --------------------------------------------------------

    if comparison_path.is_file():

        with st.container(border=True):

            chart_heading(
                "Validation vs. Test Performance",
                "Generalization on the holdout dataset",
            )

            comparison = pd.read_csv(
                comparison_path
            )

            fields = [
                "PR_AUC",
                "ROC_AUC",
                "Precision",
                "Recall",
                "F1",
                "Amount_Recall",
            ]

            labels = [
                "PR-AUC",
                "ROC-AUC",
                "Precision",
                "Recall",
                "F1-score",
                "Amount recall",
            ]

            fig = go.Figure()

            for dataset, color in [
                ("Validation", BLUE),
                ("Test", TEAL),
            ]:

                row = comparison[
                    comparison["Dataset"] == dataset
                ]

                if row.empty:
                    continue

                values = [
                    float(row.iloc[0][field]) * 100
                    for field in fields
                ]

                fig.add_trace(
                    go.Bar(
                        x=labels,
                        y=values,
                        name=dataset,
                        marker_color=color,
                        text=[
                            f"{value:.2f}%"
                            for value in values
                        ],
                        textposition="outside",
                        textfont=dict(
                            size=10,
                            color=TEXT,
                        ),
                        hovertemplate=(
                            "%{x}<br>%{y:.4f}%"
                            "<extra></extra>"
                        ),
                    )
                )

            fig.update_layout(
                barmode="group",
                bargap=0.35,
            )

            fig.update_yaxes(
                range=[0, 112],
                ticksuffix="%",
            )

            render_chart(
                fig,
                "performance_comparison",
                height=340,
                legend=True,
            )

            available = comparison[
                comparison["Dataset"].isin(
                    ["Validation", "Test"]
                )
            ].set_index("Dataset")

            if {"Validation", "Test"}.issubset(
                available.index
            ):

                difference_rows = []

                for field, label in zip(
                    fields,
                    labels,
                ):

                    validation_value = float(
                        available.loc["Validation", field]
                    )

                    test_value = float(
                        available.loc["Test", field]
                    )

                    difference_rows.append({
                        "Metric": label,
                        "Validation": validation_value,
                        "Test": test_value,
                        "Difference (pp)": (
                            test_value - validation_value
                        ) * 100,
                    })

                st.dataframe(
                    pd.DataFrame(difference_rows),
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Validation":
                            st.column_config.NumberColumn(
                                format="%.6f"
                            ),
                        "Test":
                            st.column_config.NumberColumn(
                                format="%.6f"
                            ),
                        "Difference (pp)":
                            st.column_config.NumberColumn(
                                format="%.3f"
                            ),
                    },
                )

    # --------------------------------------------------------
    # GLOBAL SHAP IMPORTANCE
    # --------------------------------------------------------

    if importance_path.is_file():

        with st.container(border=True):

            chart_heading(
                "Global SHAP Feature Importance",
                "Mean absolute SHAP contribution "
                "from the saved SHAP V2 analysis",
            )

            importance = pd.read_csv(
                importance_path
            )

            top_n = st.slider(
                "Number of features",
                min_value=5,
                max_value=len(importance),
                value=min(15, len(importance)),
                key="performance_feature_count",
            )

            top = importance.sort_values(
                "Mean_Absolute_SHAP",
                ascending=False,
            ).head(top_n).copy()

            top["Display"] = top["Feature"].map(
                lambda feature: FEATURE_NAMES.get(
                    feature,
                    feature.replace("_", " ").title(),
                )
            )

            fig = go.Figure(
                go.Bar(
                    x=top["Mean_Absolute_SHAP"],
                    y=top["Display"],
                    orientation="h",
                    width=0.55,
                    marker=dict(
                        color=top["Mean_Absolute_SHAP"],
                        colorscale=[
                            [0, "#334F7A"],
                            [0.5, "#5A73D8"],
                            [1, "#2DD4BF"],
                        ],
                        showscale=False,
                    ),
                    customdata=top[
                        [
                            "Feature",
                            "Importance_Percent",
                        ]
                    ].values,
                    hovertemplate=(
                        "%{y}<br>"
                        "Feature: %{customdata[0]}<br>"
                        "Mean |SHAP|: %{x:.6f}<br>"
                        "Share: %{customdata[1]:.2f}%"
                        "<extra></extra>"
                    ),
                )
            )

            fig.update_yaxes(
                autorange="reversed",
            )

            fig.update_xaxes(
                title="Mean absolute SHAP value",
            )

            render_chart(
                fig,
                "performance_shap",
                height=max(340, len(top) * 29),
            )

            with st.expander("Full global SHAP table"):

                st.dataframe(
                    importance,
                    hide_index=True,
                    use_container_width=True,
                )

            st.caption(
                "Global SHAP importance describes model "
                "contributions, not causal relationships."
            )

    # --------------------------------------------------------
    # AMOUNT GROUP RECALL
    # --------------------------------------------------------

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Amount Group Recall",
                "Detection across transaction amount groups",
            )

            group_labels = [
                "Tiny amount",
                "Small amount",
                "Large amount",
                "Overall",
            ]

            group_values = [
                float(m["Tiny_Amount_Recall"]) * 100,
                float(m["Small_Amount_Recall"]) * 100,
                float(m["Large_Amount_Recall"]) * 100,
                float(m["Recall"]) * 100,
            ]

            fig = go.Figure(
                go.Bar(
                    x=group_values,
                    y=group_labels,
                    orientation="h",
                    width=0.45,
                    marker_color=[
                        PURPLE,
                        AMBER,
                        TEAL,
                        BLUE,
                    ],
                    text=[
                        f"{value:.2f}%"
                        for value in group_values
                    ],
                    textposition="outside",
                    textfont=dict(
                        color=TEXT,
                        size=11,
                    ),
                    hovertemplate=(
                        "%{y}: %{x:.2f}%"
                        "<extra></extra>"
                    ),
                )
            )

            fig.update_xaxes(
                range=[0, 112],
                ticksuffix="%",
            )

            fig.update_yaxes(
                autorange="reversed",
            )

            render_chart(
                fig,
                "performance_amount_groups",
                height=260,
            )

            st.caption(
                "Groups follow the original saved "
                "evaluation definitions and may overlap."
            )

    # --------------------------------------------------------
    # ADAPTIVE THRESHOLD STRATEGY
    # --------------------------------------------------------

    with right:

        with st.container(border=True):

            chart_heading(
                "Adaptive Threshold Strategy",
                "Final decision configuration",
            )

            st.metric(
                "Strategy",
                str(m["Strategy"]),
            )

            a, b = st.columns(2)

            a.metric(
                "Global threshold",
                f"{m['Global_Threshold']:.6f}",
            )

            b.metric(
                "Small amount threshold",
                f"{m['Small_Threshold']:.6f}",
            )

            global_threshold = float(
                m["Global_Threshold"]
            )

            small_threshold = float(
                m["Small_Threshold"]
            )

            if global_threshold > 0:

                difference = (
                    1 - small_threshold / global_threshold
                ) * 100

                if difference >= 0:

                    st.caption(
                        f"Small amount threshold is "
                        f"{difference:.2f}% lower."
                    )

            st.info(
                "Stored adaptive thresholds are displayed "
                "without changing model decisions."
            )

    # --------------------------------------------------------
    # EVALUATION DETAILS
    # --------------------------------------------------------

    st.subheader("Test Evaluation Details")

    a, b, c, d = st.columns(4)

    a.metric(
        "Actual fraud",
        f"{fraud:,}",
    )

    b.metric(
        "Detected fraud",
        f"{tp:,}",
    )

    c.metric(
        "Missed fraud",
        f"{fn:,}",
    )

    d.metric(
        "Total alerts",
        f"{int(m['Alerts']):,}",
    )

    with st.expander("Complete test metrics"):

        metrics_table = (
            metrics_frame.T
            .reset_index()
        )

        metrics_table.columns = [
            "Metric",
            "Value",
        ]

        metrics_table["Value"] = (
            metrics_table["Value"].astype(str)
        )

        st.dataframe(
            metrics_table,
            hide_index=True,
            use_container_width=True,
        )

    verification_path = (
        ROOT
        / "results/final_model_v2/metric_verification.csv"
    )

    if verification_path.is_file():

        with st.expander(
            "Saved validation metric verification"
        ):

            verification = pd.read_csv(
                verification_path
            )

            if "Status" in verification.columns:

                passed = int(
                    (
                        verification["Status"]
                        .astype(str)
                        .str.upper() == "PASS"
                    ).sum()
                )

                st.metric(
                    "Saved validation checks passed",
                    f"{passed}/{len(verification)}",
                )

            st.dataframe(
                verification,
                hide_index=True,
                use_container_width=True,
            )

    st.caption(
        "Sources: saved test metrics, test predictions, "
        "validation comparison and SHAP V2 artifacts."
    )

    st.warning(
        "Synthetic research evaluation. Results do not "
        "establish real-world banking performance. "
        "Model scores are not calibrated fraud probabilities."
    )





# ============================================================
# RAG_AI_EVALUATION_DASHBOARD
# ============================================================

RAG_METRIC_NAMES = {
    "Hit@1": "Hit Rate at 1",
    "Hit@3": "Hit Rate at 3",
    "Hit@5": "Hit Rate at 5",
    "Recall@5": "Recall at 5",
    "Precision@5": "Precision at 5",
    "MRR@5": "Mean Reciprocal Rank at 5",
    "nDCG@5": "Normalized Discounted Cumulative Gain at 5",
}

RAG_METRIC_DESCRIPTIONS = {
    "Hit@1": "Queries with a relevant first result",
    "Hit@3": "Queries with a relevant result in the top 3",
    "Hit@5": "Queries with a relevant result in the top 5",
    "Recall@5": "Share of known relevant documents retrieved",
    "Precision@5": "Known relevant documents among top 5 results",
    "MRR@5": "Reciprocal rank of the first relevant result",
    "nDCG@5": "Relevance-weighted document ranking quality",
}


def rag_csv(relative_path):

    file = ROOT / "results" / relative_path

    if not file.is_file():
        raise FileNotFoundError(str(file))

    return pd.read_csv(file)


def rag_json(relative_path):

    file = ROOT / "results" / relative_path

    if not file.is_file():
        raise FileNotFoundError(str(file))

    return load_json(file)


def rag_grouped_chart(
    data,
    labels,
    colors_list,
    key,
    height=320,
):

    fig = go.Figure()

    for index, (name, values) in enumerate(data.items()):

        percentages = [
            float(value) * 100
            for value in values
        ]

        fig.add_trace(
            go.Bar(
                x=labels,
                y=percentages,
                name=name,
                marker_color=colors_list[
                    index % len(colors_list)
                ],
                text=[
                    f"{value:.1f}%"
                    for value in percentages
                ],
                textposition="outside",
                textfont=dict(
                    size=10,
                    color=TEXT,
                ),
                hovertemplate=(
                    "%{x}<br>"
                    "%{y:.3f}%"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        bargap=0.30,
    )

    fig.update_yaxes(
        range=[0, 112],
        ticksuffix="%",
    )

    render_chart(
        fig,
        key,
        height=height,
        legend=True,
    )


def rag_metric_cards(row, fields):

    cards = []

    palette = [
        TEAL,
        BLUE,
        PURPLE,
        AMBER,
    ]

    for index, field in enumerate(fields):

        value = float(row[field])

        if field.startswith(("MRR", "nDCG")):
            display = f"{value:.4f}"
        else:
            display = f"{value:.2%}"

        cards.append((
            RAG_METRIC_NAMES.get(field, field),
            display,
            palette[index % len(palette)],
            "#",
            RAG_METRIC_DESCRIPTIONS.get(field, ""),
            value * 100,
        ))

    kpi_cards(cards)


# ============================================================
# KNOWLEDGE RETRIEVAL BENCHMARK
# ============================================================

def show_rag_benchmark():

    st.subheader("Knowledge Retrieval Evaluation")

    versions = {}

    paths = {

        "Baseline":
            "rag/baseline/knowledge_evaluation_summary.csv",

        "Cleaned":
            "rag/cleaned/knowledge_evaluation_summary.csv",

        "Semantic":
            "rag/semantic/knowledge_evaluation_summary.csv",

    }

    for name, relative_path in paths.items():

        table = rag_csv(relative_path)

        row = table[
            table["evaluation_group"]
            == "Overall - unfiltered"
        ]

        if len(row) != 1:
            raise ValueError(
                f"Unexpected benchmark rows: {name}"
            )

        versions[name] = row.iloc[0]

    semantic = versions["Semantic"]

    st.caption(
        f"{int(semantic['queries'])} benchmark queries "
        "| Earlier semantic retrieval evaluation"
    )

    rag_metric_cards(
        semantic,
        [
            "Hit@1",
            "Hit@5",
            "Recall@5",
            "Precision@5",
            "MRR@5",
            "nDCG@5",
        ],
    )

    st.caption(
        "Precision and recall are measured against "
        "the available relevance labels."
    )

    with st.container(border=True):

        chart_heading(
            "Knowledge Retrieval Optimization",
            "Baseline vs. Cleaned vs. Semantic",
        )

        fields = [
            "Hit@1",
            "Recall@5",
            "Precision@5",
            "MRR@5",
            "nDCG@5",
        ]

        query_counts = {
            int(row["queries"])
            for row in versions.values()
        }

        if len(query_counts) != 1:

            st.warning(
                "Benchmark query counts differ. "
                "Comparison chart excluded."
            )

        else:

            chart_data = {

                name: [
                    float(row[field])
                    for field in fields
                ]

                for name, row in versions.items()
            }

            rag_grouped_chart(
                chart_data,
                fields,
                [
                    "#64748B",
                    BLUE,
                    TEAL,
                ],
                "rag_version_comparison",
                height=350,
            )

        rows = []

        for field in fields:

            baseline = float(
                versions["Baseline"][field]
            )

            cleaned = float(
                versions["Cleaned"][field]
            )

            final = float(
                versions["Semantic"][field]
            )

            rows.append({
                "Metric":
                    RAG_METRIC_NAMES.get(
                        field,
                        field,
                    ),

                "Baseline":
                    baseline,

                "Cleaned":
                    cleaned,

                "Semantic":
                    final,

                "Change (pp)":
                    (final - baseline) * 100,
            })

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Baseline":
                    st.column_config.NumberColumn(
                        format="%.4f"
                    ),

                "Cleaned":
                    st.column_config.NumberColumn(
                        format="%.4f"
                    ),

                "Semantic":
                    st.column_config.NumberColumn(
                        format="%.4f"
                    ),

                "Change (pp)":
                    st.column_config.NumberColumn(
                        format="%+.2f"
                    ),
            },
        )

    with st.expander("Metric definitions"):

        for field, name in RAG_METRIC_NAMES.items():

            st.markdown(
                f"**{name} ({field})**"
            )

            st.write(
                RAG_METRIC_DESCRIPTIONS[field]
            )


# ============================================================
# RETRIEVER V2 EVALUATION
# ============================================================

def show_retriever_v2():

    st.subheader("Retriever V2 Evaluation")

    st.caption(
        "Development benchmark "
        "| Known relevance labels "
        "| Not an independent holdout evaluation"
    )

    comparison = rag_csv(
        "rag/retriever_v2/comparison.csv"
    )

    latency = rag_csv(
        "rag/retriever_v2/latency_comparison.csv"
    )

    query_metrics = rag_csv(
        "rag/retriever_v2/query_metrics.csv"
    )

    dense = comparison[
        comparison["mode"] == "dense"
    ]

    if len(dense) != 1:
        raise ValueError("Dense evaluation row missing.")

    dense = dense.iloc[0]

    dense_top5 = query_metrics[
        (query_metrics["mode"] == "dense")
        & (query_metrics["k"] == 5)
    ].copy()

    if dense_top5.empty:
        raise ValueError("Dense top-5 evaluation missing.")

    if dense_top5["query_id"].duplicated().any():
        raise ValueError("Duplicate dense evaluation queries.")

    queries = dense_top5["query_id"].nunique()

    mean_metrics = dense_top5[
        [
            "known_hit",
            "known_precision",
            "known_recall",
            "known_mrr",
            "known_ndcg",
            "judged_precision",
            "judged_coverage",
            "unjudged_rate",
        ]
    ].mean()

    st.caption(
        f"{queries} in-domain development queries"
    )

    row = {

        "Hit@1":
            dense["hit_at_1"],

        "Hit@3":
            dense["hit_at_3"],

        "Hit@5":
            mean_metrics["known_hit"],

        "Recall@5":
            dense["recall_at_5"],

        "Precision@5":
            mean_metrics["known_precision"],

        "MRR@5":
            dense["mrr_at_5"],

        "nDCG@5":
            dense["ndcg_at_5"],
    }

    rag_metric_cards(
        row,
        [
            "Hit@1",
            "Hit@3",
            "Recall@5",
            "MRR@5",
            "Precision@5",
            "nDCG@5",
        ],
    )

    mode_names = {
        "dense": "Dense Retrieval",
        "reranker": "Reranker",
        "rank_fusion": "Rank Fusion",
    }

    fields = [
        "hit_at_1",
        "hit_at_3",
        "recall_at_5",
        "mrr_at_5",
        "ndcg_at_5",
    ]

    labels = [
        "Hit@1",
        "Hit@3",
        "Recall@5",
        "MRR@5",
        "nDCG@5",
    ]

    with st.container(border=True):

        chart_heading(
            "Retriever Architecture Comparison",
            "Dense Retrieval vs. Reranker vs. Rank Fusion",
        )

        chart_data = {}

        for mode in [
            "dense",
            "reranker",
            "rank_fusion",
        ]:

            selected = comparison[
                comparison["mode"] == mode
            ]

            if len(selected) != 1:
                continue

            selected = selected.iloc[0]

            chart_data[mode_names[mode]] = [

                float(selected[field])
                for field in fields
            ]

        rag_grouped_chart(
            chart_data,
            labels,
            [
                TEAL,
                PURPLE,
                BLUE,
            ],
            "rag_retriever_v2_comparison",
            height=350,
        )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Retrieval Latency",
                "Average and 95th percentile latency",
            )

            fig = go.Figure()

            names = latency["mode"].map(
                lambda value:
                    mode_names.get(value, value)
            )

            fig.add_trace(
                go.Bar(
                    x=names,
                    y=latency["mean_ms"],
                    name="Average",
                    marker_color=TEAL,
                    hovertemplate=(
                        "%{x}<br>"
                        "%{y:.2f} ms"
                        "<extra>Average</extra>"
                    ),
                )
            )

            fig.add_trace(
                go.Bar(
                    x=names,
                    y=latency["p95_ms"],
                    name="95th percentile",
                    marker_color=BLUE,
                    hovertemplate=(
                        "%{x}<br>"
                        "%{y:.2f} ms"
                        "<extra>95th percentile</extra>"
                    ),
                )
            )

            fig.update_layout(
                barmode="group",
            )

            fig.update_yaxes(
                title="Latency (ms)",
                rangemode="tozero",
            )

            render_chart(
                fig,
                "rag_retriever_latency",
                height=300,
                legend=True,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Relevance Assessment Coverage",
                "Dense Retrieval | Top 5",
            )

            coverage = float(
                mean_metrics["judged_coverage"]
            )

            unjudged = float(
                mean_metrics["unjudged_rate"]
            )

            fig = go.Figure(
                go.Pie(
                    labels=[
                        "Judged results",
                        "Unjudged results",
                    ],
                    values=[
                        coverage,
                        unjudged,
                    ],
                    hole=0.75,
                    sort=False,
                    marker=dict(
                        colors=[
                            TEAL,
                            "#475569",
                        ],
                        line=dict(
                            color=SURFACE,
                            width=3,
                        ),
                    ),
                    textinfo="percent",
                    hovertemplate=(
                        "%{label}<br>"
                        "%{percent}"
                        "<extra></extra>"
                    ),
                )
            )

            fig.add_annotation(
                x=0.5,
                y=0.5,
                text=(
                    f"<b>{coverage:.1%}</b><br>"
                    "<span style='font-size:10px'>"
                    "Judged coverage</span>"
                ),
                showarrow=False,
                font=dict(
                    size=23,
                    color=TEXT,
                ),
            )

            render_chart(
                fig,
                "rag_judgment_coverage",
                height=300,
                legend=True,
            )

    a, b, c = st.columns(3)

    a.metric(
        "Known Precision at 5",
        f"{mean_metrics['known_precision']:.2%}",
    )

    b.metric(
        "Judged Precision at 5",
        f"{mean_metrics['judged_precision']:.2%}",
    )

    c.metric(
        "Judged Coverage at 5",
        f"{mean_metrics['judged_coverage']:.2%}",
    )

    st.info(
        "Judged Precision measures relevance among "
        "assessed results only. Unassessed documents "
        "are not confirmed negatives."
    )

    with st.expander("Retriever evaluation tables"):

        st.dataframe(
            comparison,
            hide_index=True,
            use_container_width=True,
        )

        st.dataframe(
            latency,
            hide_index=True,
            use_container_width=True,
        )


# ============================================================
# HISTORICAL RETRIEVAL RELIABILITY
# ============================================================

def show_historical_evaluation():

    st.subheader("Historical Retrieval Evaluation")

    summary = rag_csv(
        "rag/historical_retrieval_summary.csv"
    )

    verification = rag_csv(
        "rag/historical_retrieval_verification.csv"
    )

    passed_mask = (

        verification["Passed"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "pass"])
    )

    passed = int(passed_mask.sum())
    total = len(verification)
    failed = total - passed

    case_passed = int(
        summary["Passed_Checks"].sum()
    )

    case_total = int(
        summary["Total_Checks"].sum()
    )

    average_latency = float(
        summary["Retrieval_Time_ms"].mean()
    )

    kpi_cards([

        (
            "Historical verification",
            f"{passed}/{total}",
            GREEN if failed == 0 else RED,
            "#",
            "All saved historical checks",
            passed / total * 100
            if total else None,
        ),

        (
            "Case-level checks",
            f"{case_passed}/{case_total}",
            TEAL,
            "#",
            "Checks summarized by case",
            case_passed / case_total * 100
            if case_total else None,
        ),

        (
            "Average retrieval latency",
            f"{average_latency:.2f} ms",
            BLUE,
            "ms",
            "Saved historical retrieval timing",
            None,
        ),

        (
            "Evaluation cases",
            len(summary),
            PURPLE,
            "#",
            "TP, TN, FP and FN cases",
            None,
        ),

    ])

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Historical Verification Status",
                "Saved technical validation checks",
            )

            donut(
                ["Passed", "Failed"],
                [passed, failed],
                [GREEN, RED],
                "Checks",
                "rag_history_verification",
                height=260,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Historical Retrieval Latency",
                "Measured latency by investigation case",
            )

            horizontal_bars(
                summary["Case"],
                summary["Retrieval_Time_ms"],
                BLUE,
                "rag_history_latency",
                title="Latency (ms)",
                height=260,
            )

    with st.container(border=True):

        chart_heading(
            "Historical Evidence Composition",
            "Labels in the all-class retrieval group",
        )

        fig = go.Figure()

        for field, label, color in [

            (
                "All_Fraud_Count",
                "Historical fraud",
                RED,
            ),

            (
                "All_Legitimate_Count",
                "Historical legitimate",
                TEAL,
            ),

        ]:

            fig.add_trace(
                go.Bar(
                    x=summary["Case"],
                    y=summary[field],
                    name=label,
                    marker_color=color,
                    width=0.40,
                )
            )

        fig.update_layout(
            barmode="stack",
        )

        fig.update_yaxes(
            dtick=1,
            tickformat="d",
            rangemode="tozero",
        )

        render_chart(
            fig,
            "rag_history_composition",
            height=260,
            legend=True,
        )

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("Full historical verification"):

        st.dataframe(
            verification,
            hide_index=True,
            use_container_width=True,
        )

    if failed:

        st.error(
            f"{failed} historical validation checks failed."
        )

    elif total:

        st.success(
            f"All {total} saved historical checks passed."
        )

    st.caption(
        "Technical verification does not establish "
        "the real-world correctness of fraud decisions."
    )


# ============================================================
# HYBRID RAG PIPELINE
# ============================================================

def show_hybrid_evaluation():

    st.subheader("Hybrid RAG Pipeline")

    summary = pd.DataFrame(
        rag_json("rag/hybrid_context_v2/summary.json")
    )

    if summary.empty:
        raise ValueError("Hybrid context summary is empty.")

    generated = int(
        summary["generated_queries"].sum()
    )

    accepted = int(
        summary["accepted_queries"].sum()
    )

    rejected = int(
        summary["rejected_queries"].sum()
    )

    if generated != accepted + rejected:

        st.warning(
            "Generated query counts do not reconcile."
        )

    average_latency = float(
        summary["latency_ms"].mean()
    )

    kpi_cards([

        (
            "Generated queries",
            generated,
            BLUE,
            "#",
            "Across available investigation cases",
            None,
        ),

        (
            "Accepted queries",
            accepted,
            TEAL,
            "+",
            "Accepted by query validation",
            accepted / generated * 100
            if generated else None,
        ),

        (
            "Rejected queries",
            rejected,
            RED,
            "X",
            "Rejected by query validation",
            rejected / generated * 100
            if generated else None,
        ),

        (
            "Average context latency",
            f"{average_latency:.2f} ms",
            PURPLE,
            "ms",
            "Hybrid context construction",
            None,
        ),

    ])

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Evidence Context Composition",
                "Knowledge documents and historical cases",
            )

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=summary["case_id"],
                    y=summary["context_documents"],
                    name="Knowledge documents",
                    marker_color=TEAL,
                )
            )

            fig.add_trace(
                go.Bar(
                    x=summary["case_id"],
                    y=summary["historical_cases"],
                    name="Historical cases",
                    marker_color=BLUE,
                )
            )

            fig.update_layout(
                barmode="group",
            )

            fig.update_yaxes(
                dtick=1,
                tickformat="d",
            )

            render_chart(
                fig,
                "rag_hybrid_evidence",
                height=280,
                legend=True,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Context Construction Latency",
                "Hybrid RAG processing time by case",
            )

            horizontal_bars(
                summary["case_id"],
                summary["latency_ms"],
                PURPLE,
                "rag_hybrid_latency",
                title="Latency (ms)",
                height=280,
            )

    with st.container(border=True):

        chart_heading(
            "Retrieved vs. Selected Documents",
            "Candidate documents and final context",
        )

        fig = go.Figure()

        for field, name, color in [

            (
                "unique_retrieved_documents",
                "Retrieved candidates",
                BLUE,
            ),

            (
                "context_documents",
                "Selected context",
                TEAL,
            ),

        ]:

            fig.add_trace(
                go.Bar(
                    x=summary["case_id"],
                    y=summary[field],
                    name=name,
                    marker_color=color,
                )
            )

        fig.update_layout(
            barmode="group",
        )

        fig.update_yaxes(
            dtick=1,
            tickformat="d",
        )

        render_chart(
            fig,
            "rag_hybrid_document_selection",
            height=280,
            legend=True,
        )

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Query acceptance indicates structural "
        "validation, not semantic correctness."
    )


# ============================================================
# QWEN REPORT GENERATION
# ============================================================

def show_llm_evaluation():

    st.subheader("LLM Report Generation")

    summary = rag_json(
        "llm/qwen_reports_v2/generation_summary.json"
    )

    reports = summary.get("reports", [])

    rows = []

    for report in reports:

        generation = report["generation"]

        rows.append({

            "Case ID":
                report["case_id"],

            "Findings":
                report["findings"],

            "Recommended checks":
                report["recommended_checks"],

            "Input tokens":
                generation["input_tokens"],

            "Output tokens":
                generation["output_tokens"],

            "Attempts":
                generation["attempts"],

            "Generation seconds":
                generation["generation_seconds"],

        })

    frame = pd.DataFrame(rows)

    if frame.empty:
        st.info("No successful generation records.")
        return

    successful = int(
        summary["successful_cases"]
    )

    if successful != len(frame):

        st.warning(
            "Report count differs from saved summary."
        )

    average_time = float(
        frame["Generation seconds"].mean()
    )

    st.caption(
        str(summary["model"])
        + " | Controlled Armenian report rendering"
    )

    kpi_cards([

        (
            "Successful report records",
            successful,
            TEAL,
            "#",
            "Saved successful generation cases",
            None,
        ),

        (
            "Generated findings",
            int(frame["Findings"].sum()),
            BLUE,
            "#",
            "Evidence-based selected findings",
            None,
        ),

        (
            "Recommended checks",
            int(frame["Recommended checks"].sum()),
            PURPLE,
            "#",
            "Selected investigation actions",
            None,
        ),

        (
            "Average generation time",
            f"{average_time:.2f} sec",
            AMBER,
            "s",
            "Recorded LLM generation time",
            None,
        ),

    ])

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "LLM Generation Latency",
                "Recorded inference time per case",
            )

            horizontal_bars(
                frame["Case ID"],
                frame["Generation seconds"],
                TEAL,
                "rag_llm_generation_time",
                title="Seconds",
                height=280,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Report Evidence Structure",
                "Findings and recommended checks",
            )

            fig = go.Figure()

            for field, color in [

                ("Findings", TEAL),

                ("Recommended checks", BLUE),

            ]:

                fig.add_trace(
                    go.Bar(
                        x=frame["Case ID"],
                        y=frame[field],
                        name=field,
                        marker_color=color,
                    )
                )

            fig.update_layout(
                barmode="group",
            )

            fig.update_yaxes(
                dtick=1,
                tickformat="d",
            )

            render_chart(
                fig,
                "rag_llm_report_structure",
                height=280,
                legend=True,
            )

    with st.container(border=True):

        chart_heading(
            "LLM Token Usage",
            "Input and output tokens by case",
        )

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=frame["Case ID"],
                y=frame["Input tokens"],
                name="Input tokens",
                marker_color=BLUE,
            )
        )

        fig.add_trace(
            go.Bar(
                x=frame["Case ID"],
                y=frame["Output tokens"],
                name="Output tokens",
                marker_color=TEAL,
            )
        )

        fig.update_layout(
            barmode="group",
        )

        fig.update_yaxes(
            title="Tokens",
            rangemode="tozero",
        )

        render_chart(
            fig,
            "rag_llm_token_usage",
            height=280,
            legend=True,
        )

    st.dataframe(
        frame,
        hide_index=True,
        use_container_width=True,
    )

    a, b, c = st.columns(3)

    a.metric(
        "Execution time",
        f"{float(summary['execution_seconds']):.2f} sec",
    )

    b.metric(
        "Human review",
        "Required"
        if summary.get("human_review_required")
        else "Not confirmed",
    )

    c.metric(
        "Holdout evaluation",
        "Reported complete"
        if summary.get("holdout_evaluated")
        else "Not evaluated",
    )

    st.warning(
        "Successful report generation is not equivalent "
        "to factual accuracy or hallucination-free output. "
        "The saved summary does not establish "
        "independent grounding accuracy."
    )


# ============================================================
# EVALUATION DATASET VALIDATION
# ============================================================

def show_evaluation_dataset():

    st.subheader("Evaluation Dataset & Reliability")

    summary = rag_json(
        "rag/evaluation_validation/validation_summary.json"
    )

    full = summary["full_dataset"]

    development = summary["development"]

    holdout = summary["holdout"]

    validation = summary["validation"]

    passed = int(
        validation["passed_checks"]
    )

    total = int(
        validation["total_checks"]
    )

    kpi_cards([

        (
            "Evaluation queries",
            full["queries"],
            BLUE,
            "#",
            "Full benchmark dataset",
            None,
        ),

        (
            "Development queries",
            development["queries"],
            TEAL,
            "#",
            "Development partition",
            None,
        ),

        (
            "Holdout queries",
            holdout["queries"],
            PURPLE,
            "#",
            "Internal model-assisted holdout",
            None,
        ),

        (
            "Dataset validation checks",
            f"{passed}/{total}",
            GREEN if (
                total > 0 and passed == total
            ) else RED,
            "#",
            "Saved structural validation results",
            passed / total * 100
            if total else None,
        ),

    ])

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Evaluation Dataset Split",
                "Development and internal holdout",
            )

            donut(
                [
                    "Development",
                    "Holdout",
                ],
                [
                    development["queries"],
                    holdout["queries"],
                ],
                [
                    TEAL,
                    PURPLE,
                ],
                "Queries",
                "rag_dataset_split",
                height=270,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Query Difficulty Distribution",
                "Full benchmark difficulty levels",
            )

            difficulty = full["difficulty_counts"]

            horizontal_bars(
                list(difficulty.keys()),
                list(difficulty.values()),
                [
                    GREEN,
                    BLUE,
                    AMBER,
                ],
                "rag_query_difficulty",
                title="Queries",
                height=270,
                integer=True,
            )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            chart_heading(
                "Query Domain Distribution",
                "In-domain and out-of-domain queries",
            )

            donut(
                [
                    "In-domain",
                    "Out-of-domain",
                ],
                [
                    full["in_domain_queries"],
                    full["out_of_domain_queries"],
                ],
                [
                    TEAL,
                    AMBER,
                ],
                "Queries",
                "rag_dataset_domain",
                height=270,
            )

    with right:

        with st.container(border=True):

            chart_heading(
                "Relevance Label Coverage",
                "Assessed query-document pairs",
            )

            donut(
                [
                    "Assessed",
                    "Unassessed",
                ],
                [
                    full["assessed_pairs"],
                    full["unassessed_pairs"],
                ],
                [
                    BLUE,
                    "#475569",
                ],
                "Pairs",
                "rag_dataset_assessment",
                height=270,
            )

    a, b, c = st.columns(3)

    a.metric(
        "Assessment coverage",
        f"{full['assessment_coverage_percent']:.2f}%",
    )

    b.metric(
        "Covered documents",
        full["covered_documents"],
    )

    c.metric(
        "Query families",
        full["query_families"],
    )

    with st.container(border=True):

        st.subheader("Evaluation Limitations")

        st.write(
            "Label status:",
            summary.get("label_status"),
        )

        st.write(
            "Label completeness:",
            summary.get("label_completeness"),
        )

        st.write(
            "Holdout type:",
            summary.get("holdout_type"),
        )

        for limitation in summary.get("limitations", []):

            st.write("- " + str(limitation))

        st.warning(
            "Dataset validation checks establish "
            "structural consistency. They do not "
            "establish retrieval accuracy."
        )


# ============================================================
# RAG AI MAIN PAGE
# ============================================================

def show_rag_ai_evaluation():

    st.header("RAG & AI Evaluation")

    st.caption(
        "Retrieval quality | Evidence integration "
        "| Report generation reliability"
    )

    try:

        verification = rag_csv(
            "rag/historical_retrieval_verification.csv"
        )

        mask = (
            verification["Passed"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "pass"])
        )

        historical_passed = int(mask.sum())

        historical_total = len(verification)

        validation_summary = rag_json(
            "rag/evaluation_validation/"
            "validation_summary.json"
        )

        validation = validation_summary["validation"]

        dataset_passed = int(
            validation["passed_checks"]
        )

        dataset_total = int(
            validation["total_checks"]
        )

        hybrid = pd.DataFrame(
            rag_json(
                "rag/hybrid_context_v2/summary.json"
            )
        )

        generated = int(
            hybrid["generated_queries"].sum()
        )

        accepted = int(
            hybrid["accepted_queries"].sum()
        )

        generation = rag_json(
            "llm/qwen_reports_v2/"
            "generation_summary.json"
        )

        successful = int(
            generation["successful_cases"]
        )

        kpi_cards([

            (
                "Historical verification",
                f"{historical_passed}/{historical_total}",
                GREEN if (
                    historical_total > 0
                    and historical_passed == historical_total
                ) else RED,
                "#",
                "Saved historical validation checks",
                historical_passed / historical_total * 100
                if historical_total else None,
            ),

            (
                "Evaluation dataset validation",
                f"{dataset_passed}/{dataset_total}",
                BLUE,
                "#",
                "Structural verification checks",
                dataset_passed / dataset_total * 100
                if dataset_total else None,
            ),

            (
                "Accepted retrieval queries",
                f"{accepted}/{generated}",
                TEAL,
                "#",
                "Hybrid RAG query validation",
                accepted / generated * 100
                if generated else None,
            ),

            (
                "Successful AI reports",
                successful,
                PURPLE,
                "#",
                "Saved generation success count",
                None,
            ),

        ])

    except Exception as error:

        st.warning(
            f"Overview metrics unavailable: {error}"
        )

    sections = {

        "Knowledge Benchmark":
            show_rag_benchmark,

        "Retriever V2":
            show_retriever_v2,

        "Historical Retrieval":
            show_historical_evaluation,

        "Hybrid RAG":
            show_hybrid_evaluation,

        "LLM Generation":
            show_llm_evaluation,

        "Dataset & Reliability":
            show_evaluation_dataset,

    }

    selected = st.radio(
        "Evaluation section",
        list(sections.keys()),
        horizontal=True,
        key="rag_evaluation_section",
        label_visibility="collapsed",
    )

    try:

        sections[selected]()

    except Exception as error:

        st.error(
            f"Cannot load evaluation section: {error}"
        )

    st.divider()

    st.caption(
        "Evaluation data are loaded from saved research "
        "artifacts. Benchmark populations are kept separate."
    )

    st.warning(
        "Research prototype with partial relevance labels. "
        "Independent report grounding and production "
        "banking performance are not established."
    )



def main():

    st.set_page_config(
        page_title="AI Fraud Investigation Assistant",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_theme()

    portfolio, valid_cases, errors = load_portfolio()

    if not valid_cases:

        st.error(
            "No valid investigation reports found."
        )

        for error in errors:
            st.write(error)

        st.stop()

    page, case_id = show_sidebar(
        list(valid_cases.keys()),
        errors,
    )

    hero()

    context, report = valid_cases[case_id]

    if page == "Overview Dashboard":

        show_overview(portfolio)

    elif page == "Transaction Analysis":

        show_case_header(context)
        show_transaction(context)

    elif page == "SHAP Explainability":

        show_case_header(context)
        show_shap(context)

    elif page == "Historical Cases":

        show_case_header(context)
        show_historical(context)

    elif page == "Knowledge RAG":

        show_case_header(context)
        show_knowledge(context, report)

    elif page == "RAG & AI Evaluation":

        show_rag_ai_evaluation()

    elif page == "Model Performance":

        show_model_performance()

    elif page == "Investigation Report":

        show_case_header(context)
        show_report(context, report, case_id)

    st.divider()

    st.markdown(
        """
<div class="footer">
    AI FRAUD INVESTIGATION ASSISTANT<br>
    XGBoost · SHAP · FAISS · HYBRID RAG · QWEN<br>
    RESEARCH PROTOTYPE — HUMAN REVIEW REQUIRED
</div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
