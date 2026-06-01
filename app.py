"""FinSight AI：上市公司智能财务诊断与投资评级平台。

运行方式：
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from modules.advanced_analysis import (
    BENCHMARKS,
    calculate_dupont,
    compare_with_benchmark,
    detect_frontier_signals,
    run_cashflow_stress_test,
)
from modules.data_loader import get_data_profile, load_sample_data, read_table_file, read_text_file
from modules.financial_metrics import calculate_financial_metrics, format_metrics_for_display
from modules.llm_client import build_prompt, call_llm
from modules.charts import (
    apply_plotly_theme,
    show_cashflow_profit_chart,
    show_income_profit_chart,
    show_line_chart,
    show_risk_count_chart,
    show_score_gauge,
)
from modules.report_generator import generate_markdown_report
from modules.risk_rules import identify_risk_flags, risks_to_dataframe
from modules.scoring import MAX_SCORES, calculate_financial_score


BASE_DIR = Path(__file__).resolve().parent
DISCLAIMER = "本系统基于公开财务数据自动生成分析内容，仅供参考，不构成任何投资建议。"


st.set_page_config(
    page_title="FinSight AI",
    page_icon="FS",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_dotenv()


@st.cache_resource(show_spinner=False)
def _get_css() -> str:
    """返回 FinSight AI 白色专业金融科技主题 CSS 字符串（缓存）。"""
    return """
        <style>
        :root {
            --bg: #f5f7fa;
            --panel: #ffffff;
            --panel-2: #f8f9fb;
            --border: rgba(0,0,0,.08);
            --text: #1a1a2e;
            --muted: #64748b;
            --accent: #2563eb;
            --accent-light: #eff4ff;
            --green: #10b981;
            --yellow: #f59e0b;
            --red: #ef4444;
        }
        .stApp {
            background: #f5f7fa;
            color: var(--text);
        }
        .main .block-container {
            max-width: 1200px;
            padding-top: 1rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stVerticalBlock"] {
            gap: .8rem;
        }
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid rgba(0,0,0,.06);
        }
        section[data-testid="stSidebar"] img {
            display: block;
            margin: .35rem auto .1rem auto;
            border-radius: 10px;
            border: 1px solid rgba(37,99,235,.12);
            background: rgba(37,99,235,.03);
            padding: .2rem;
        }
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {
            color: var(--muted) !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            border: 1px solid transparent;
            border-radius: 8px;
            padding: .35rem .55rem;
            margin: .06rem 0;
            color: #475569 !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: rgba(37,99,235,.05);
            border-color: rgba(37,99,235,.15);
            color: #2563eb !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] [aria-checked="true"] {
            background: rgba(37,99,235,.08) !important;
            border-color: rgba(37,99,235,.25) !important;
            color: #2563eb !important;
            font-weight: 700;
        }
        .stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
        .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
        .stCaptionContainer,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: #334155;
        }
        .stMarkdown strong, .stMarkdown b,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] b {
            color: #1a1a2e;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] p,
        [data-testid="stExpander"] div,
        [data-testid="stExpander"] span {
            color: #334155 !important;
        }
        h1, h2, h3 {
            color: var(--text);
            letter-spacing: 0;
        }
        h1 { font-size: 2.2rem; }
        h2 {
            font-size: 1.3rem;
            border-bottom: 1px solid var(--border);
            padding-bottom: .55rem;
        }
        .hero {
            padding: 1.5rem 0 1rem;
            border-bottom: 1px solid rgba(37,99,235,.15);
            margin-bottom: 1.2rem;
        }
        .hero-title {
            font-size: 2.6rem;
            line-height: 1.15;
            font-weight: 800;
            color: #1a1a2e;
            margin: .2rem 0;
        }
        .hero-subtitle {
            color: #2563eb;
            font-size: 1.05rem;
            font-weight: 600;
            margin-bottom: .6rem;
        }
        .page-header {
            margin: .2rem 0 .9rem;
            padding: .9rem 1.1rem;
            border: 1px solid rgba(37,99,235,.12);
            border-radius: 10px;
            background: linear-gradient(135deg, rgba(37,99,235,.04), rgba(37,99,235,.01));
        }
        .page-kicker {
            display: inline-flex;
            color: #2563eb;
            font-size: .72rem;
            font-weight: 700;
            letter-spacing: .05em;
            text-transform: uppercase;
            margin-bottom: .3rem;
        }
        .page-title {
            color: #1a1a2e;
            font-size: 1.4rem;
            line-height: 1.25;
            font-weight: 800;
            margin-bottom: .2rem;
        }
        .page-subtitle {
            color: var(--muted);
            line-height: 1.7;
            max-width: 880px;
            font-size: .92rem;
        }
        .eyebrow {
            display: inline-flex;
            color: #2563eb;
            border: 1px solid rgba(37,99,235,.25);
            background: rgba(37,99,235,.06);
            padding: .25rem .55rem;
            border-radius: 999px;
            font-size: .74rem;
            font-weight: 700;
        }
        .card, .metric-card, .risk-card, .role-card {
            background: #ffffff;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1rem 1.1rem;
            height: 100%;
            box-shadow: 0 1px 3px rgba(0,0,0,.06);
        }
        .card:hover, .risk-card:hover, .role-card:hover, .insight-card:hover {
            border-color: rgba(37,99,235,.2);
            box-shadow: 0 4px 12px rgba(0,0,0,.08);
            transition: all .18s ease;
        }
        .card-title {
            color: #1a1a2e;
            font-weight: 700;
            font-size: .95rem;
            margin-bottom: .4rem;
            line-height: 1.4;
        }
        .muted {
            color: var(--muted);
            line-height: 1.7;
            font-size: .9rem;
        }
        .copy {
            color: #475569;
            line-height: 1.75;
            font-size: .93rem;
        }
        .status-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .7rem;
            margin: .3rem 0 .9rem;
        }
        .status-card {
            border: 1px solid rgba(0,0,0,.06);
            border-radius: 9px;
            background: #ffffff;
            padding: .75rem .85rem;
            box-shadow: 0 1px 2px rgba(0,0,0,.03);
        }
        .status-label {
            color: var(--muted);
            font-size: .74rem;
            margin-bottom: .25rem;
        }
        .status-value {
            color: #1a1a2e;
            font-size: 1.2rem;
            font-weight: 800;
            line-height: 1.25;
        }
        .status-foot {
            color: #94a3b8;
            font-size: .7rem;
            margin-top: .2rem;
        }
        .metric-label {
            color: var(--muted);
            font-size: .76rem;
            margin-bottom: .3rem;
        }
        .metric-value {
            color: #1a1a2e;
            font-size: 1.5rem;
            font-weight: 800;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid rgba(0,0,0,.06);
            border-radius: 9px;
            padding: .75rem .85rem;
            box-shadow: 0 1px 2px rgba(0,0,0,.03);
        }
        div[data-testid="stMetricLabel"] p {
            color: var(--muted) !important;
            font-size: .76rem;
        }
        div[data-testid="stMetricValue"] {
            color: #1a1a2e !important;
            font-weight: 800;
        }
        .insight-card {
            border: 1px solid rgba(37,99,235,.12);
            background: rgba(37,99,235,.03);
            border-radius: 9px;
            padding: .9rem;
            height: 100%;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: .25rem;
            border-bottom: 1px solid rgba(0,0,0,.08);
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            border: 1px solid transparent;
            border-radius: 8px 8px 0 0;
            padding: .5rem .8rem;
            color: #64748b;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(37,99,235,.06);
            border-color: rgba(37,99,235,.15);
            color: #2563eb;
            font-weight: 600;
        }
        .tag {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 2.5rem;
            border-radius: 999px;
            padding: .15rem .55rem;
            font-size: .73rem;
            font-weight: 700;
        }
        .tag-high { color: #b91c1c; background: rgba(239,68,68,.10); border: 1px solid rgba(239,68,68,.28); }
        .tag-mid { color: #b45309; background: rgba(245,158,11,.10); border: 1px solid rgba(245,158,11,.28); }
        .tag-low { color: #047857; background: rgba(16,185,129,.10); border: 1px solid rgba(16,185,129,.28); }
        .small-list {
            display: grid;
            gap: .5rem;
        }
        .small-list div {
            color: #475569;
            border-left: 2px solid rgba(37,99,235,.4);
            padding-left: .65rem;
            line-height: 1.6;
            font-size: .9rem;
        }
        .disclaimer {
            margin-top: 1.4rem;
            color: #64748b;
            border: 1px solid rgba(0,0,0,.08);
            background: #f8f9fb;
            border-radius: 8px;
            padding: .65rem .85rem;
            font-size: .85rem;
        }
        .stDataFrame {
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
        }
        textarea, input {
            border-radius: 8px !important;
        }
        button[kind="primary"] {
            background: #2563eb !important;
            color: #ffffff !important;
            border: 0 !important;
            font-weight: 600 !important;
        }
        button[kind="primary"]:hover {
            background: #1d4ed8 !important;
        }
        @media (max-width: 900px) {
            .status-grid {
                grid-template-columns: 1fr 1fr;
            }
            .hero-title {
                font-size: 2rem;
            }
        }
        </style>
        """


def inject_css() -> None:
    """注入白色专业金融科技风格样式（CSS 字符串缓存于 _get_css）。"""
    st.markdown(_get_css(), unsafe_allow_html=True)


def sidebar_config() -> dict[str, Any]:
    """侧边栏导航、上传区和高级设置。"""
    logo_path = BASE_DIR / "assets" / "logo.png"
    if logo_path.exists():
        st.sidebar.image(str(logo_path), width=80)
    st.sidebar.markdown(
        """
        <div style="padding:.8rem 0 .5rem;text-align:center;">
            <div style="font-size:1.4rem;font-weight:800;color:#2563eb;">FinSight AI</div>
            <div style="font-size:.76rem;color:#64748b;margin-top:.25rem;">智能财务分析平台</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.info("上传您的财务报表，或直接使用示例数据体验全部功能。")

    page = st.sidebar.radio(
        "页面导航",
        ["首页", "上传数据", "财务分析", "风险评估", "AI 智能分析", "报告导出"],
    )

    st.sidebar.divider()
    with st.sidebar.expander("高级设置", expanded=False):
        st.caption("未配置时自动使用演示分析模式。")
        api_key = st.text_input("API 密钥", type="password")
        base_url = st.text_input("Base URL", value="https://api.deepseek.com")
        model = st.text_input("模型名称", value="deepseek-chat")
        temperature = st.slider("创造力", 0.0, 1.0, 0.3, 0.1, help="0=严谨分析，1=大胆创新")

    return {
        "page": page,
        "llm": {
            "api_key": api_key.strip() or None,
            "base_url": base_url.strip() or None,
            "model": model.strip() or "deepseek-chat",
            "temperature": temperature,
        },
    }


def load_current_data(page: str) -> dict[str, Any]:
    """读取上传文件；未上传时使用内置样例数据（已缓存）。"""
    with st.sidebar.expander("上传财务报表", expanded=page == "上传数据"):
        st.caption("未上传时自动使用示例数据演示。")
        income_file = st.file_uploader("利润表 Excel / CSV", type=["csv", "xlsx", "xls"], key="income_file")
        balance_file = st.file_uploader("资产负债表 Excel / CSV", type=["csv", "xlsx", "xls"], key="balance_file")
        cash_file = st.file_uploader("现金流量表 Excel / CSV", type=["csv", "xlsx", "xls"], key="cash_file")
        report_file = st.file_uploader("年报 PDF / TXT", type=["pdf", "txt"], key="report_file")

    has_uploads = any(
        f is not None for f in [income_file, balance_file, cash_file, report_file]
    )

    if has_uploads:
        data: dict[str, Any] = {"source": "用户上传数据", "errors": []}
        errors: list[str] = []
        for key, file, label in [
            ("income", income_file, "利润表"),
            ("balance", balance_file, "资产负债表"),
            ("cash", cash_file, "现金流量表"),
        ]:
            if file is not None:
                table, error = read_table_file(file)
                if error:
                    errors.append(f"{label}：{error}")
                else:
                    data[key] = table
            else:
                # 部分上传时用示例数据补位
                pass

        if report_file is not None:
            text, error = read_text_file(report_file)
            if error:
                errors.append(f"年报：{error}")
            else:
                data["annual_report_text"] = text

        # 未上传的表格用示例数据补充
        if "income" not in data:
            data["income"] = load_sample_data(BASE_DIR)["income"]
        if "balance" not in data:
            data["balance"] = load_sample_data(BASE_DIR)["balance"]
        if "cash" not in data:
            data["cash"] = load_sample_data(BASE_DIR)["cash"]
        if "annual_report_text" not in data:
            data["annual_report_text"] = load_sample_data(BASE_DIR)["annual_report_text"]
        data["errors"] = errors
    else:
        data = {"source": "内置示例数据", **load_sample_data(BASE_DIR), "errors": []}

    return data


@st.cache_data(show_spinner="正在计算财务指标与风险评分...")
def build_analysis_context(data: dict[str, Any]) -> dict[str, Any]:
    """统一计算指标、风险和评分。"""
    metrics_df, merged_df, warnings, missing_reasons = calculate_financial_metrics(
        data["income"], data["balance"], data["cash"]
    )
    risks = identify_risk_flags(metrics_df, merged_df)
    risks_df = risks_to_dataframe(risks)
    score_result = calculate_financial_score(metrics_df, risks, data.get("annual_report_text", ""))
    metrics_display_df = format_metrics_for_display(metrics_df)
    return {
        "metrics_df": metrics_df,
        "merged_df": merged_df,
        "warnings": warnings,
        "missing_reasons": missing_reasons,
        "risks": risks,
        "risks_df": risks_df,
        "score_result": score_result,
        "metrics_display_df": metrics_display_df,
    }


def page_header(title: str, subtitle: str, kicker: str = "FinSight AI") -> None:
    """统一页面标题和说明文案。"""
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{html.escape(kicker)}</div>
            <div class="page-title">{html.escape(title)}</div>
            <div class="page-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_bar(context: dict[str, Any], data: dict[str, Any]) -> None:
    """页面顶部状态摘要，降低页面跳转后的理解成本。"""
    score = context["score_result"].get("总分", "暂无")
    rating = context["score_result"].get("最终评级", "暂无")
    risk_count = count_real_risks(context["risks"])
    years = len(context["metrics_df"])
    st.markdown(
        f"""
        <div class="status-grid">
            <div class="status-card">
                <div class="status-label">数据来源</div>
                <div class="status-value">{html.escape(str(data.get("source", "未知")))}</div>
                <div class="status-foot">上传数据优先，未上传则使用示例</div>
            </div>
            <div class="status-card">
                <div class="status-label">健康评分</div>
                <div class="status-value">{html.escape(str(score))}</div>
                <div class="status-foot">满分 100 分，基于多维指标计算</div>
            </div>
            <div class="status-card">
                <div class="status-label">综合评级</div>
                <div class="status-value">{html.escape(str(rating))}</div>
                <div class="status-foot">增持 / 中性 / 减持</div>
            </div>
            <div class="status-card">
                <div class="status-label">风险预警</div>
                <div class="status-value">{risk_count}</div>
                <div class="status-foot">触发预警的风险事项</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_executive_summary(context: dict[str, Any]) -> None:
    """展示企业管理层摘要。"""
    metrics_df = context["metrics_df"]
    if metrics_df.empty:
        return
    latest = metrics_df.sort_values("年份").iloc[-1]
    score = context["score_result"].get("总分", "暂无")
    rating = context["score_result"].get("最终评级", "暂无")
    risk_names = [
        risk.get("风险名称", "")
        for risk in context["risks"]
        if risk.get("风险名称") not in {"未触发重大红旗", "数据不足"}
    ]
    top_risks = "、".join(risk_names[:3]) if risk_names else "暂未触发重大红旗"
    revenue_growth = format_percent_value(latest.get("营业收入增长率"))
    cash_quality = format_number_value(latest.get("经营现金流/净利润"))
    debt_ratio = format_percent_value(latest.get("资产负债率"))
    st.markdown(
        f"""
        <div class="status-grid">
            <div class="status-card">
                <div class="status-label">系统评级</div>
                <div class="status-value">{html.escape(str(rating))}</div>
                <div class="status-foot">综合评分 {html.escape(str(score))}/100</div>
            </div>
            <div class="status-card">
                <div class="status-label">成长性观察</div>
                <div class="status-value">{revenue_growth}</div>
                <div class="status-foot">最新年度营业收入增长率</div>
            </div>
            <div class="status-card">
                <div class="status-label">现金流质量</div>
                <div class="status-value">{cash_quality}</div>
                <div class="status-foot">经营现金流/净利润</div>
            </div>
            <div class="status-card">
                <div class="status-label">杠杆水平</div>
                <div class="status-value">{debt_ratio}</div>
                <div class="status-foot">最新年度资产负债率</div>
            </div>
        </div>
        <div class="card">
            <div class="card-title">一句话诊断</div>
            <div class="copy">系统当前识别的核心关注点为：{html.escape(top_risks)}。建议优先查看评分与风险预警，再深入全面诊断页了解智能审计、ESG 披露和现金流压力测试的详细分析。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_home() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">AI 驱动的智能财务分析</div>
            <div class="hero-title">FinSight AI</div>
            <div class="hero-subtitle">一眼看透企业经营健康状况</div>
            <div class="muted" style="max-width:720px;">上传财务报表，AI 自动计算核心指标、识别风险信号、生成专业分析报告。无需财务背景，也能读懂企业。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    highlights = [
        ("智能指标计算", "盈利、成长、偿债、现金流等 12+ 项核心指标，趋势图表一目了然。", "#2563eb"),
        ("风险预警系统", "利润质量、应收账款、偿债、现金流等六大类关键风险自动识别。", "#ef4444"),
        ("AI 深度解读", "大模型生成专业分析报告，四大角色联合研判。", "#10b981"),
        ("一键导出报告", "汇总所有分析结果，一键生成 Markdown 格式专业报告。", "#f59e0b"),
    ]
    cols = st.columns(4)
    for (title, desc, color), col in zip(highlights, cols):
        with col:
            st.markdown(
                f'<div class="card" style="border-top:3px solid {color};">'
                f'<div class="card-title">{title}</div>'
                f'<div class="muted">{desc}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div style="margin-top:2rem;padding:1rem 1.2rem;border-radius:10px;background:linear-gradient(135deg,rgba(37,99,235,.06),rgba(37,99,235,.02));border:1px solid rgba(37,99,235,.12);text-align:center;">
            <span style="color:#64748b;font-size:.9rem;">左侧选择"上传数据"开始分析，或</span>
            <span style="color:#2563eb;font-weight:700;font-size:.9rem;">直接使用示例数据体验</span>
            <span style="color:#64748b;font-size:.9rem;">，无需注册、无需配置。</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_upload(data: dict[str, Any], context: dict[str, Any]) -> None:
    page_header(
        "上传财务报表",
        "上传利润表、资产负债表、现金流量表和年报文本，系统自动识别字段与年份范围，数据缺失时会给出友好提示。",
        "数据导入",
    )
    render_status_bar(context, data)
    st.info(f"当前使用：{data['source']}")
    for error in data.get("errors", []):
        st.warning(error)

    tabs = st.tabs(["利润表", "资产负债表", "现金流量表", "年报文本"])
    for tab, key, title in zip(tabs[:3], ["income", "balance", "cash"], ["利润表", "资产负债表", "现金流量表"]):
        with tab:
            show_table_profile(title, data[key])
    with tabs[3]:
        text = data.get("annual_report_text", "")
        c1, c2 = st.columns(2)
        c1.metric("文本长度", f"{len(text):,} 字符")
        c2.metric("预览长度", f"{min(len(text), 5000):,} 字符")
        st.text_area("年报文本预览", text[:5000], height=320)


def show_table_profile(title: str, df: pd.DataFrame) -> None:
    """展示表格预览和字段质量。"""
    profile = get_data_profile(df)
    cols = st.columns(4)
    cols[0].metric("行数", profile["rows"])
    cols[1].metric("字段数", len(profile["columns"]))
    cols[2].metric("年份范围", profile["year_range"])
    cols[3].metric("缺失单元格", profile["missing_cells"])
    st.write(f"**{title}字段：** " + ("、".join(profile["columns"]) or "暂无字段"))
    if profile["missing_columns"]:
        st.warning("存在缺失值字段：" + "、".join(profile["missing_columns"]))
    st.dataframe(df.head(10), use_container_width=True)


def page_finance(data: dict[str, Any], context: dict[str, Any]) -> None:
    page_header(
        "财务指标分析",
        "自动计算盈利能力、成长能力、偿债能力、现金流质量和营运效率指标，通过趋势图与可视化看板呈现企业经营全貌。",
        "财务诊断",
    )
    render_status_bar(context, data)
    for warning in context["warnings"]:
        st.warning(warning)
    if context["missing_reasons"]:
        with st.expander("无法计算或部分缺失指标提示", expanded=False):
            for reason in context["missing_reasons"].values():
                st.write("- " + reason)

    metrics_df = context["metrics_df"]
    score_result = context["score_result"]

    tabs = st.tabs(["指标数据", "趋势图表", "综合看板", "评分拆解"])

    with tabs[0]:
        st.subheader("财务指标一览")
        if metrics_df.empty:
            st.warning("暂无可展示指标。")
        else:
            st.dataframe(context["metrics_display_df"], use_container_width=True)

    with tabs[1]:
        st.subheader("指标趋势分析")
        if metrics_df.empty:
            st.info("缺少数据，无法绘制趋势图。")
        else:
            col1, col2 = st.columns(2)
            with col1:
                show_line_chart(metrics_df, ["毛利率", "净利率", "ROE", "ROA"], "盈利能力指标趋势", percent=True)
                show_line_chart(metrics_df, ["资产负债率"], "资产负债率趋势", percent=True)
            with col2:
                show_line_chart(metrics_df, ["营业收入增长率", "净利润增长率"], "成长能力指标趋势", percent=True)
                show_line_chart(metrics_df, ["经营现金流/净利润", "应收账款周转率", "存货周转率"], "现金流质量与营运效率", percent=False)

    with tabs[2]:
        st.subheader("可视化看板")
        risk_count = count_real_risks(context["risks"])
        cols = st.columns(4)
        cols[0].metric("财务健康总分", score_result.get("总分", "暂无"))
        cols[1].metric("系统评级", score_result.get("最终评级", "暂无"))
        cols[2].metric("风险预警数量", risk_count)
        cols[3].metric("数据年份数", len(metrics_df))

        col1, col2 = st.columns([1, 1])
        with col1:
            show_income_profit_chart(context["merged_df"])
        with col2:
            show_score_gauge(score_result.get("总分", 0), score_result.get("最终评级", "暂无"))

        col3, col4 = st.columns(2)
        with col3:
            show_cashflow_profit_chart(context["merged_df"])
        with col4:
            show_risk_count_chart(context["risks_df"])

    with tabs[3]:
        st.subheader("评分拆解")
        render_score_breakdown(score_result)


def page_risk(context: dict[str, Any], data: dict[str, Any]) -> None:
    page_header(
        "风险识别与深度分析",
        "智能识别财务风险信号，结合杜邦拆解、行业对标、ESG 扫描、压力测试与审计关注点，多维度评估风险。",
        "风险预警",
    )

    risk_levels = pd.DataFrame(context["risks"])
    real_risks = risk_levels[~risk_levels["风险名称"].isin(["未触发重大红旗", "数据不足"])] if not risk_levels.empty else pd.DataFrame()
    high_count = int((real_risks["风险等级"] == "高").sum()) if not real_risks.empty else 0
    mid_count = int((real_risks["风险等级"] == "中").sum()) if not real_risks.empty else 0
    low_count = int((real_risks["风险等级"] == "低").sum()) if not real_risks.empty else 0

    frontier_df = detect_frontier_signals(
        context["metrics_df"], context["merged_df"],
        data.get("annual_report_text", ""), context["risks"],
    )
    dupont_df = calculate_dupont(context["metrics_df"], context["merged_df"])

    tabs = st.tabs(["风险预警", "全面诊断", "杜邦拆解", "行业对标", "压力测试", "审计关注点"])

    with tabs[0]:
        st.markdown(
            f"""
            <div class="status-grid">
                <div class="status-card"><div class="status-label">高风险</div><div class="status-value" style="color:#ef4444;">{high_count}</div><div class="status-foot">需要优先解释和核查</div></div>
                <div class="status-card"><div class="status-label">中风险</div><div class="status-value" style="color:#f59e0b;">{mid_count}</div><div class="status-foot">建议持续跟踪</div></div>
                <div class="status-card"><div class="status-label">低风险</div><div class="status-value" style="color:#10b981;">{low_count}</div><div class="status-foot">常规关注事项</div></div>
                <div class="status-card"><div class="status-label">分析方式</div><div class="status-value">多维评估</div><div class="status-foot">规则引擎 + AI 联合研判</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for risk in context["risks"]:
            level = risk.get("风险等级", "低")
            tag_class = {"高": "tag-high", "中": "tag-mid", "低": "tag-low"}.get(level, "tag-low")
            st.markdown(
                f"""
                <div class="risk-card">
                    <div style="display:flex;justify-content:space-between;gap:1rem;align-items:center;">
                        <div class="card-title">{html.escape(str(risk.get("风险名称", "")))}</div>
                        <span class="tag {tag_class}">{html.escape(str(level))}</span>
                    </div>
                    <div class="muted"><b>触发原因：</b>{html.escape(str(risk.get("触发原因", "")))}</div>
                    <div class="muted"><b>对应指标证据：</b>{html.escape(str(risk.get("对应指标证据", "")))}</div>
                    <div class="muted"><b>AI解释建议：</b>{html.escape(str(risk.get("AI解释建议", "")))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")

    with tabs[1]:
        st.subheader("全面诊断扫描")
        cols = st.columns(3)
        for index, row in frontier_df.iterrows():
            with cols[index % 3]:
                st.markdown(
                    f"""
                    <div class="insight-card">
                        <div class="card-title">{html.escape(str(row["前沿关注点"]))}</div>
                        <span class="tag {frontier_tag_class(str(row["判断"]))}">{html.escape(str(row["判断"]))}</span>
                        <div class="muted" style="margin-top:.5rem;"><b>证据：</b>{html.escape(str(row["证据"]))}</div>
                        <div class="muted"><b>建议：</b>{html.escape(str(row["建议"]))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.write("")
        st.dataframe(frontier_df, use_container_width=True)

    with tabs[2]:
        st.subheader("杜邦分析：ROE 驱动拆解")
        if dupont_df.empty:
            st.info("缺少收入、净利润、资产或权益字段，无法计算杜邦拆解。")
        else:
            st.dataframe(format_dupont_for_display(dupont_df), use_container_width=True)
            fig = px.line(
                dupont_df, x="年份", y=["净利率", "总资产周转率", "权益乘数", "杜邦ROE"],
                markers=True, title="杜邦拆解趋势",
                labels={"value": "数值", "variable": "拆解项"},
                color_discrete_sequence=["#2563eb", "#10b981", "#f59e0b", "#ef4444"],
            )
            st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
            latest = dupont_df.sort_values("年份").iloc[-1]
            st.info(
                f"最新年度 ROE 主要由净利率 {latest['净利率']:.2%}、"
                f"总资产周转率 {latest['总资产周转率']:.2f} 和权益乘数 {latest['权益乘数']:.2f} 共同驱动。"
            )

    with tabs[3]:
        st.subheader("行业示例基准对标")
        benchmark_name = st.selectbox("选择行业基准", list(BENCHMARKS.keys()))
        benchmark_df = compare_with_benchmark(context["metrics_df"], benchmark_name)
        if benchmark_df.empty:
            st.info("暂无可对标指标。")
        else:
            st.dataframe(format_benchmark_for_display(benchmark_df), use_container_width=True)
            status_counts = benchmark_df["判断"].value_counts().reset_index()
            status_counts.columns = ["判断", "数量"]
            fig = px.bar(
                status_counts, x="判断", y="数量", color="判断",
                title="优弱势指标分布",
                color_discrete_map={"优于基准": "#10b981", "弱于基准": "#ef4444", "数据缺失": "#94a3b8"},
            )
            st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
        st.caption("行业基准为参考示例阈值，不代表真实行业数据库。")

    with tabs[4]:
        st.subheader("现金流压力测试")
        c1, c2 = st.columns(2)
        with c1:
            revenue_change = st.slider("收入变动情景", -30, 20, -10, 1) / 100
            margin_change = st.slider("净利率变动情景（百分点）", -10, 8, -3, 1) / 100
        with c2:
            collection_change = st.slider("回款变化对收入的影响", -25, 10, -8, 1) / 100
            debt_cost_change = st.slider("融资成本上升幅度", 0, 8, 2, 1) / 100
        stress = run_cashflow_stress_test(
            context["metrics_df"], context["merged_df"],
            revenue_change, margin_change, collection_change, debt_cost_change,
        )
        show_stress_result(stress)

    with tabs[5]:
        st.subheader("审计关注点与披露线索")
        audit_rows = frontier_df[frontier_df["前沿关注点"].isin(["数据治理就绪度", "ESG/气候披露扫描", "智能审计重点科目"])]
        st.dataframe(audit_rows, use_container_width=True)
        st.markdown(
            """
            <div class="card">
                <div class="card-title">分析维度说明</div>
                <div class="small-list">
                    <div><b>数据质量评估：</b>自动识别财务数据完整性，追踪可追溯的计算链路。</div>
                    <div><b>智能审计映射：</b>从风险预警自动关联审计重点科目，展示风险导向审计思路。</div>
                    <div><b>ESG / 气候披露：</b>将非财务文本信息纳入投研和风险判断。</div>
                    <div><b>压力测试：</b>模拟收入、毛利率、回款和融资成本变化对现金流的冲击。</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_ai(context: dict[str, Any], data: dict[str, Any], llm_config: dict[str, Any]) -> None:
    page_header(
        "AI 智能分析",
        "AI 引擎分步生成分析报告，同时提供财务、审计、投资、管理四大专业视角的联合研判。",
        "AI 解读",
    )

    tabs = st.tabs(["AI 分析报告", "多角色观点"])

    with tabs[0]:
        st.caption("按经营概况 → 财务解读 → 风险分析 → 投资评级四步生成专业报告。")
        if st.button("开始 AI 分析", type="primary", key="btn_ai_report"):
            run_ai_pipeline(context, data, llm_config)

        ensure_ai_results(context, data, llm_config)
        sections = [
            ("第一步：经营概况", "annual_summary"),
            ("第二步：财务深度解读", "financial_analysis"),
            ("第三步：风险专项分析", "risk_analysis"),
            ("第四步：投资评级报告", "rating_report"),
        ]
        for title, key in sections:
            with st.expander(title, expanded=False):
                st.markdown(st.session_state.get(key, "尚未生成。"))

    with tabs[1]:
        st.caption("综合财务分析师、审计师、投资者和首席分析师四大专业视角的联合研判。")
        if st.button("生成多角色观点", type="primary", key="btn_multi_role"):
            ensure_ai_results(context, data, llm_config)
            run_multi_role(context, data, llm_config)

        if "multi_role_analysis" not in st.session_state:
            ensure_ai_results(context, data, llm_config)
            run_multi_role(context, data, llm_config)

        text = st.session_state.get("multi_role_analysis", "")
        role_sections = {
            "财务分析师观点": extract_section(text, "财务分析师观点", "审计师观点"),
            "审计师观点": extract_section(text, "审计师观点", "普通投资者观点"),
            "普通投资者观点": extract_section(text, "普通投资者观点", "首席分析师综合结论"),
        }
        cols = st.columns(3)
        for col, (title, body) in zip(cols, role_sections.items()):
            with col:
                st.markdown(
                    f'<div class="role-card"><div class="card-title">{title}</div>{markdown_to_html(body)}</div>',
                    unsafe_allow_html=True,
                )
        st.subheader("首席分析师综合结论")
        conclusion = extract_section(text, "首席分析师综合结论", None) or text
        st.markdown(f'<div class="role-card">{markdown_to_html(conclusion)}</div>', unsafe_allow_html=True)


def page_export(context: dict[str, Any], data: dict[str, Any], llm_config: dict[str, Any]) -> None:
    page_header(
        "生成分析报告",
        "汇总全部财务指标、风险预警、深度分析和 AI 解读，一键生成 Markdown 格式专业分析报告。",
        "报告导出",
    )
    ensure_ai_results(context, data, llm_config)
    if "multi_role_analysis" not in st.session_state:
        run_multi_role(context, data, llm_config)

    company_name = st.text_input("公司名称", value="示例科技股份有限公司")
    frontier_df = detect_frontier_signals(
        context["metrics_df"], context["merged_df"],
        data.get("annual_report_text", ""), context["risks"],
    )
    benchmark_df = compare_with_benchmark(context["metrics_df"], "智能制造/工业软件（示例）")
    report_md = generate_markdown_report(
        company_name=company_name,
        metrics_display_df=context["metrics_display_df"],
        risks_df=context["risks_df"],
        annual_summary=st.session_state.get("annual_summary", ""),
        financial_analysis=st.session_state.get("financial_analysis", ""),
        risk_analysis=st.session_state.get("risk_analysis", ""),
        multi_role_analysis=st.session_state.get("multi_role_analysis", ""),
        rating_report=st.session_state.get("rating_report", ""),
        score_result=context["score_result"],
        frontier_df=frontier_df,
        benchmark_df=benchmark_df,
    )

    col1, col2 = st.columns(2)
    with col1:
        copy_button(report_md)
    with col2:
        st.download_button(
            "下载 Markdown 报告",
            data=report_md.encode("utf-8-sig"),
            file_name=f"{company_name}_FinSight_AI_财务分析报告.md",
            mime="text/markdown",
            use_container_width=True,
        )

    preview_tab, source_tab = st.tabs(["阅读预览", "Markdown 源码"])
    with preview_tab:
        st.markdown(report_md)
    with source_tab:
        st.text_area("Markdown 源码", report_md, height=480)


def frontier_tag_class(level: str) -> str:
    """为前沿分析判断映射标签颜色。"""
    if any(word in level for word in ["高", "偏弱", "不足", "重点"]):
        return "tag-high"
    if any(word in level for word in ["中", "一般", "披露", "常规"]):
        return "tag-mid"
    return "tag-low"


def format_dupont_for_display(dupont_df: pd.DataFrame) -> pd.DataFrame:
    """格式化杜邦拆解表。"""
    rows: list[dict[str, str]] = []
    for _, row in dupont_df.iterrows():
        rows.append(
            {
                "年份": str(int(row["年份"])) if not pd.isna(row.get("年份")) else "未知",
                "净利率": "无法计算" if pd.isna(row.get("净利率")) else f"{float(row['净利率']):.2%}",
                "总资产周转率": "无法计算" if pd.isna(row.get("总资产周转率")) else f"{float(row['总资产周转率']):.2f}",
                "权益乘数": "无法计算" if pd.isna(row.get("权益乘数")) else f"{float(row['权益乘数']):.2f}",
                "杜邦ROE": "无法计算" if pd.isna(row.get("杜邦ROE")) else f"{float(row['杜邦ROE']):.2%}",
            }
        )
    return pd.DataFrame(rows, dtype="string")


def format_benchmark_for_display(benchmark_df: pd.DataFrame) -> pd.DataFrame:
    """格式化行业对标表。"""
    rows: list[dict[str, str]] = []
    percent_metrics = {"毛利率", "净利率", "资产负债率", "经营现金流/净利润"}
    for _, row in benchmark_df.iterrows():
        metric = str(row["指标"])
        rows.append(
            {
                "指标": metric,
                "最新值": format_benchmark_value(row["最新值"], metric, percent_metrics),
                "行业基准": format_benchmark_value(row["行业基准"], metric, percent_metrics),
                "差异": str(row.get("差异", "无法判断")),
                "判断": str(row.get("判断", "无法判断")),
            }
        )
    return pd.DataFrame(rows, dtype="string")


def format_benchmark_value(value: Any, metric: str, percent_metrics: set[str]) -> str:
    """格式化行业对标数值，保证展示列全部为字符串类型。"""
    if value is None or pd.isna(value):
        return "无法计算"
    if metric in percent_metrics and "周转率" not in metric and metric != "经营现金流/净利润":
        return f"{float(value):.2%}"
    return f"{float(value):.2f}"


def show_stress_result(stress: dict[str, Any]) -> None:
    """展示现金流压力测试结果。"""
    level = str(stress.get("压力等级", "资料不足"))
    st.markdown(f'<span class="tag {frontier_tag_class(level)}">{html.escape(level)}</span>', unsafe_allow_html=True)
    if "收入情景" not in stress:
        st.warning(stress.get("说明", "无法压力测试。"))
        return

    cols = st.columns(4)
    cols[0].metric("情景收入", f"{stress['收入情景']:,.0f}")
    cols[1].metric("情景净利润", f"{stress['利润情景']:,.0f}")
    cols[2].metric("情景经营现金流", f"{stress['经营现金流情景']:,.0f}")
    ratio = stress.get("经营现金流/净利润情景")
    cols[3].metric("情景现金流/净利润", "无法计算" if ratio is None else f"{ratio:.2f}")

    chart_df = pd.DataFrame(
        {
            "项目": ["情景收入", "情景净利润", "情景经营现金流"],
            "金额": [stress["收入情景"], stress["利润情景"], stress["经营现金流情景"]],
        }
    )
    fig = px.bar(
        chart_df,
        x="项目",
        y="金额",
        title="压力测试情景结果",
        color="项目",
        color_discrete_sequence=["#2563eb", "#10b981", "#ef4444"],
    )
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
    st.caption(str(stress.get("说明", "")))


def ensure_ai_results(context: dict[str, Any], data: dict[str, Any], llm_config: dict[str, Any]) -> None:
    """如果尚未生成 AI 结果，则自动生成一次。"""
    required = ["annual_summary", "financial_analysis", "risk_analysis", "rating_report"]
    if all(key in st.session_state for key in required):
        return
    run_ai_pipeline(context, data, llm_config)


def run_ai_pipeline(context: dict[str, Any], data: dict[str, Any], llm_config: dict[str, Any]) -> None:
    """四步调用大模型生成分析内容。前三步并行，第四步依赖前三步结果。"""
    with st.spinner("正在生成 AI 分析内容..."):
        metrics_text = context["metrics_display_df"].to_string(index=False)
        risks_text = context["risks_df"].to_string(index=False)
        score_text = json.dumps(context["score_result"], ensure_ascii=False, indent=2)
        annual_text = data.get("annual_report_text", "")[:80000]

        # Step 1-3: 年报摘要、财务解释、风险解释相互独立，并行调用
        tasks = {
            "annual_summary": lambda: call_model(
                build_prompt("annual_summary", annual_report_text=annual_text), llm_config
            ),
            "financial_analysis": lambda: call_model(
                build_prompt("financial_analysis", financial_metrics_table=metrics_text), llm_config
            ),
            "risk_analysis": lambda: call_model(
                build_prompt("risk_analysis", risk_flags=risks_text), llm_config
            ),
        }
        results: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(fn): key for key, fn in tasks.items()}
            for future in as_completed(futures):
                results[futures[future]] = future.result()

        annual_summary = results["annual_summary"]
        financial_analysis = results["financial_analysis"]
        risk_analysis = results["risk_analysis"]

        # Step 4: 评级报告依赖前三步结果，串行调用
        rating_report = call_model(
            build_prompt(
                "rating_report",
                annual_report_summary=annual_summary,
                financial_analysis=financial_analysis,
                risk_analysis=risk_analysis,
                score_result=score_text,
                rule_based_rating=context["score_result"]["最终评级"],
            ),
            llm_config,
        )

    st.session_state["annual_summary"] = annual_summary
    st.session_state["financial_analysis"] = financial_analysis
    st.session_state["risk_analysis"] = risk_analysis
    st.session_state["rating_report"] = rating_report


def run_multi_role(context: dict[str, Any], data: dict[str, Any], llm_config: dict[str, Any]) -> None:
    """调用多角色分析 Prompt。"""
    company_context = "\n\n".join(
        [
            "财务指标：\n" + context["metrics_display_df"].to_string(index=False),
            "风险红旗：\n" + context["risks_df"].to_string(index=False),
            "评分结果：\n" + json.dumps(context["score_result"], ensure_ascii=False, indent=2),
            "年报摘要：\n" + st.session_state.get("annual_summary", data.get("annual_report_text", "")[:3000]),
        ]
    )
    st.session_state["multi_role_analysis"] = call_model(
        build_prompt("multi_role", company_analysis_context=company_context),
        llm_config,
    )


def call_model(prompt: str, llm_config: dict[str, Any]) -> str:
    """用页面配置调用大模型。"""
    return call_llm(
        prompt,
        api_key=llm_config.get("api_key"),
        base_url=llm_config.get("base_url"),
        model=llm_config.get("model"),
        temperature=llm_config.get("temperature", 0.3),
    )


def render_score_breakdown(score_result: dict[str, Any]) -> None:
    """展示评分维度和进度条。"""
    dimension_scores = score_result.get("维度得分", {})
    if not dimension_scores:
        st.info("暂无评分拆解。")
        return

    cols = st.columns(3)
    for index, (name, score) in enumerate(dimension_scores.items()):
        max_score = MAX_SCORES.get(name, 10)
        ratio = 0 if max_score == 0 else min(float(score) / max_score, 1)
        with cols[index % 3]:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{name}</div>
                    <div class="metric-value">{float(score):g}<span style="font-size:.8rem;color:#9ca9bd;"> / {max_score}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(ratio)


def count_real_risks(risks: list[dict[str, Any]]) -> int:
    """统计真实触发的风险红旗数量。"""
    return sum(1 for risk in risks if risk.get("风险名称") not in {"未触发重大红旗", "数据不足"})


def format_percent_value(value: Any) -> str:
    """格式化百分比，供 HTML 卡片展示。"""
    if value is None or pd.isna(value):
        return "无法计算"
    return f"{float(value):.2%}"


def format_number_value(value: Any) -> str:
    """格式化普通数值，供 HTML 卡片展示。"""
    if value is None or pd.isna(value):
        return "无法计算"
    return f"{float(value):.2f}"


def extract_section(text: str, start_title: str, end_title: str | None) -> str:
    """从多角色 Markdown 中提取某个二级标题部分。"""
    start_token = f"## {start_title}"
    start = text.find(start_token)
    if start == -1:
        return ""
    start += len(start_token)
    if end_title is None:
        return text[start:].strip()
    end = text.find(f"## {end_title}", start)
    return text[start:end if end != -1 else None].strip()


def markdown_to_html(markdown_text: str) -> str:
    """将简单 Markdown 文本转换为卡片内 HTML。"""
    lines = []
    for raw in markdown_text.splitlines():
        line = html.escape(raw.strip())
        if not line:
            continue
        if line.startswith("-"):
            lines.append(f'<p class="muted">{line}</p>')
        else:
            lines.append(f'<p class="muted">{line}</p>')
    return "".join(lines) or '<p class="muted">尚未生成。</p>'


def copy_button(text: str) -> None:
    """提供浏览器复制按钮。"""
    payload = json.dumps(text, ensure_ascii=False)
    components.html(
        f"""
        <button id="copy-btn" style="
            width:100%;height:40px;border:0;border-radius:8px;
            background:#2563eb;color:#fff;font-weight:600;cursor:pointer;">
            复制报告
        </button>
        <script>
        const btn = document.getElementById("copy-btn");
        btn.onclick = async () => {{
            await navigator.clipboard.writeText({payload});
            btn.innerText = "已复制";
            setTimeout(() => btn.innerText = "复制报告", 1600);
        }};
        </script>
        """,
        height=48,
    )


def show_disclaimer() -> None:
    st.markdown(f'<div class="disclaimer">免责声明：{DISCLAIMER}</div>', unsafe_allow_html=True)


def main() -> None:
    inject_css()
    config = sidebar_config()
    data = load_current_data(config["page"])
    context = build_analysis_context(data)

    page = config["page"]
    if page == "首页":
        page_home()
    elif page == "上传数据":
        page_upload(data, context)
    elif page == "财务分析":
        page_finance(data, context)
    elif page == "风险评估":
        page_risk(context, data)
    elif page == "AI 智能分析":
        page_ai(context, data, config["llm"])
    elif page == "报告导出":
        page_export(context, data, config["llm"])
    show_disclaimer()


if __name__ == "__main__":
    main()
