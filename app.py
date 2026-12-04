import hashlib
import json
import os

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)


ROOT = Path(__file__).resolve().parent

CONTEXT_DIR = ROOT / "results/rag/hybrid_context_v2"

REPORT_DIR = ROOT / "results/llm/qwen_reports_v2"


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

    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"

    return str(value)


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
                escape(str(text)),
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

    amount = transaction.get("amount")

    if amount is not None:
        add(f"Գործարքի գումար՝ {amount:,.2f} ԱՄՆ դոլար")

    add(
        f"Վաճառողի կատեգորիա՝ "
        f"{transaction.get('category', 'Unavailable')}"
    )

    decision = (
        "Կասկածելի է դասակարգվել"
        if model["prediction"] == 1
        else "Կասկածելի չի դասակարգվել"
    )

    add(f"Մոդելի որոշում՝ {decision}")

    add(f"Մոդելի գնահատական՝ {model['fraud_score']:.8f}")

    add(f"Որոշման շեմ՝ {model['threshold']:.8f}")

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

        for number, item in enumerate(
            report[key], start=1
        ):

            add(f"{number}. {item['text']}")

            add(
                "Հղումներ՝ "
                + ", ".join(item["references"]),
                "small",
            )

    add("Պատմական համեմատություններ", "heading")

    historical = context["historical_evidence"]["cases"]

    add(
        f"Հասանելի համեմատական գործարքների քանակ՝ "
        f"{len(historical)}։"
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

    add("Օգտագործված գիտելիքների աղբյուրներ", "heading")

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
            42, 24,
            f"AI Fraud Investigation Assistant | {report['case_id']}"
        )

        canvas.drawRightString(
            A4[0] - 42,
            24,
            f"{document.page}",
        )

        canvas.restoreState()

    pdf.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    return buffer.getvalue()


def get_shap_dataframe(context):

    rows = []

    groups = (
        "risk_indicators",
        "score_reducing_indicators",
    )

    for group in groups:

        for item in context["shap_evidence"][group]:

            rows.append({
                "Feature": FEATURE_NAMES.get(
                    item["feature"],
                    item["feature"],
                ),

                "Feature code": item["feature"],

                "Feature value": item.get(
                    "feature_value"
                ),

                "SHAP": item["shap_value"],

                "Direction": (
                    "Risk increasing"
                    if item["shap_value"] > 0
                    else "Score reducing"
                ),
            })

    frame = pd.DataFrame(rows)

    if not frame.empty:

        frame = frame.sort_values(
            "SHAP",
            ascending=False,
        )

    return frame


def show_report_section(report, section, title):

    st.subheader(title)

    for index, item in enumerate(
        report[section],
        start=1,
    ):

        st.write(f"{index}. {item['text']}")

        st.caption(
            "Հղումներ՝ "
            + ", ".join(item["references"])
        )


def main():

    st.set_page_config(
        page_title="AI Fraud Investigation Assistant",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("AI Fraud Investigation Assistant")

    st.caption(
        "Explainable Card Payment Analysis with Hybrid RAG"
    )

    st.info(
        "Համակարգը հետաքննությանն աջակցող ուսումնական "
        "նախատիպ է և չի կայացնում վերջնական որոշում "
        "խարդախության վերաբերյալ։"
    )

    case_ids = sorted(
        path.name.replace("_report.json", "")
        for path in REPORT_DIR.glob(
            "CASE-*_report.json"
        )
        if (
            CONTEXT_DIR
            / path.name.replace("_report.json", ".json")
        ).is_file()
    )

    if not case_ids:

        st.error("No investigation reports found.")

        st.stop()

    with st.sidebar:

        st.header("Investigation")

        selected_case = st.selectbox(
            "Select case",
            case_ids,
        )

        st.divider()

        st.subheader("System architecture")

        st.write("XGBoost")
        st.write("SHAP Explainability")
        st.write("Historical FAISS")
        st.write("Knowledge RAG")
        st.write("Qwen3-8B")
        st.write("Armenian Report Renderer")

        st.divider()

        st.caption(
            "Synthetic case demonstration"
        )

    try:

        context, report = load_case(
            selected_case
        )

    except Exception as error:

        st.error(str(error))

        st.stop()

    model = context["model_prediction"]

    transaction = context["transaction"]

    st.header(selected_case)

    if model["prediction"] == 1:

        st.warning(
            "Flagged — մոդելը գործարքը դասակարգել է "
            "որպես կասկածելի։"
        )

    else:

        st.info(
            "Not flagged — մոդելը գործարքը չի "
            "դասակարգել որպես կասկածելի։"
        )

    col1, col2, col3, col4 = st.columns(4)

    amount = transaction.get("amount")

    col1.metric(
        "Transaction amount",
        f"${amount:,.2f}"
        if amount is not None else "N/A",
    )

    col2.metric(
        "Model score",
        f"{model['fraud_score']:.6f}",
    )

    col3.metric(
        "Decision threshold",
        f"{model['threshold']:.6f}",
    )

    col4.metric(
        "Score margin",
        f"{model['score_margin']:+.6f}",
    )

    st.caption(
        "Model score is not a calibrated fraud probability."
    )

    tabs = st.tabs([
        "Transaction & Behavior",
        "SHAP Explainability",
        "Historical Cases",
        "Knowledge RAG",
        "Investigation Report",
    ])

    with tabs[0]:

        left, right = st.columns(2)

        with left:

            st.subheader("Transaction information")

            transaction_frame = pd.DataFrame([
                {
                    "Field": key,
                    "Value": format_number(value),
                }
                for key, value in transaction.items()
            ])

            st.dataframe(
                transaction_frame,
                hide_index=True,
            )

        with right:

            st.subheader("Behavioral context")

            behavior_frame = pd.DataFrame([
                {
                    "Feature": key,
                    "Value": format_number(value),
                }
                for key, value in context[
                    "behavioral_context"
                ].items()
            ])

            st.dataframe(
                behavior_frame,
                hide_index=True,
            )

    with tabs[1]:

        st.subheader("SHAP Model Contributions")

        st.caption(
            "Positive SHAP values increase the raw "
            "model output. Negative values decrease it."
        )

        shap_frame = get_shap_dataframe(context)

        if shap_frame.empty:

            st.warning("No approved SHAP indicators available.")

        else:

            chart_data = (
                shap_frame
                .groupby("Feature")["SHAP"]
                .sum()
                .to_frame()
            )

            st.bar_chart(chart_data)

            st.dataframe(
                shap_frame,
                hide_index=True,
            )

        st.info(
            "SHAP արժեքները ներկայացված են log-odds "
            "սանդղակով և չեն հանդիսանում "
            "պատճառահետևանքային ապացույցներ։"
        )

    with tabs[2]:

        st.subheader("Similar Historical Transactions")

        historical = context[
            "historical_evidence"
        ]["cases"]

        rows = []

        for item in historical:

            groups = ", ".join(
                f"{group['group']} #{group['rank']}"
                for group in item["retrieval_groups"]
            )

            features = item["features"]

            rows.append({
                "Reference": item["reference_id"],

                "Synthetic label":
                    item["historical_label"],

                "Distance":
                    item.get("euclidean_distance"),

                "Amount":
                    features.get(
                        "amt",
                        features.get("amount"),
                    ),

                "Hour":
                    features.get("hour"),

                "Category":
                    features.get("category"),

                "Retrieval groups": groups,
            })

        st.metric(
            "Historical candidates",
            len(rows),
        )

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
        )

        for item in historical:

            with st.expander(
                f"{item['reference_id']} — Features"
            ):

                st.json(item["features"])

        st.warning(
            "Պատմական գործարքների նմանությունը չի "
            "հաստատում ընթացիկ գործարքի իրական "
            "կարգավիճակը կամ քարտապանի ինքնությունը։"
        )

    with tabs[3]:

        st.subheader("Knowledge Retrieval")

        retrieval = context["retrieval_status"]

        a, b, c = st.columns(3)

        a.metric(
            "Accepted queries",
            retrieval["accepted_queries"],
        )

        b.metric(
            "Rejected queries",
            retrieval["rejected_queries"],
        )

        c.metric(
            "Context documents",
            len(context["knowledge_evidence"]),
        )

        st.dataframe(
            pd.DataFrame(retrieval["queries"]),
            hide_index=True,
        )

        used_references = set(
            report["used_references"]
        )

        for document in context[
            "knowledge_evidence"
        ]:

            doc_id = document["document_id"]

            cited = (
                "Cited in report"
                if doc_id in used_references
                else "Retrieved context"
            )

            with st.expander(
                f"{doc_id} | {document['title']} | {cited}"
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

        with st.expander("Mandatory privacy policy — PB-012"):

            st.write(
                context["mandatory_privacy_policy"]["content"]
            )

        st.caption(
            "Retrieved documents are candidates; "
            "retrieval does not establish factual relevance."
        )

    with tabs[4]:

        st.subheader(
            "Գործարքի հետաքննության հաշվետվություն"
        )

        st.caption(
            "Qwen3-8B evidence selection + "
            "Armenian template rendering"
        )

        show_report_section(
            report,
            "summary",
            "Ամփոփ եզրակացություն",
        )

        st.divider()

        show_report_section(
            report,
            "findings",
            "Հիմնական դիտարկումներ",
        )

        st.divider()

        show_report_section(
            report,
            "recommended_checks",
            "Առաջարկվող ստուգումներ",
        )

        with st.expander("Հաշվետվության սահմանափակումներ"):

            for item in report["limitations"]:
                st.write("- " + item)

        with st.expander("Report generation metadata"):

            st.json(report["generation"])

        st.divider()

        try:

            pdf_bytes = build_pdf(
                context,
                report,
            )

            st.download_button(
                label="Ներբեռնել PDF հաշվետվությունը",
                data=pdf_bytes,
                file_name=f"{selected_case}_report.pdf",
                mime="application/pdf",
            )

        except Exception as error:

            st.error(
                f"PDF export unavailable: {error}"
            )

        st.download_button(
            label="Download JSON Report",
            data=json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            ).encode("utf-8"),

            file_name=(
                f"{selected_case}_report.json"
            ),

            mime="application/json",
        )

        st.warning(
            "Հաշվետվությունը ենթակա է մասնագետի "
            "պարտադիր վերանայման։"
        )


if __name__ == "__main__":
    main()