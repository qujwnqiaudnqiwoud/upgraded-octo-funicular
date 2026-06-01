"""FinSight AI 图表渲染模块。

提供统一的 Plotly 主题 + 趋势图、对比图、仪表盘等可视化组件。
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.financial_metrics import find_column


def apply_plotly_theme(fig: go.Figure) -> go.Figure:
    """统一 Plotly 白色主题。"""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#475569", "family": "Microsoft YaHei, Segoe UI, sans-serif"},
        title={"font": {"color": "#1a1a2e", "size": 15}},
        margin={"l": 10, "r": 20, "t": 54, "b": 20},
        xaxis={"gridcolor": "rgba(0,0,0,.06)", "zerolinecolor": "rgba(0,0,0,.1)"},
        yaxis={"gridcolor": "rgba(0,0,0,.06)", "zerolinecolor": "rgba(0,0,0,.1)"},
        legend={"orientation": "h", "y": -0.18},
    )
    return fig


def show_line_chart(df: pd.DataFrame, columns: list[str], title: str, percent: bool = False) -> None:
    """绘制指标趋势折线图。"""
    valid_cols = [col for col in columns if col in df.columns and not df[col].isna().all()]
    if df.empty or not valid_cols:
        st.info(f"缺少数据，无法绘制：{title}")
        return

    chart_df = df[["年份"] + valid_cols].copy()
    y_label = "数值"
    if percent:
        for col in valid_cols:
            chart_df[col] = chart_df[col] * 100
        y_label = "百分比（%）"
    fig = px.line(
        chart_df,
        x="年份",
        y=valid_cols,
        markers=True,
        title=title,
        labels={"value": y_label, "variable": "指标"},
        color_discrete_sequence=["#2563eb", "#10b981", "#f59e0b", "#ef4444"],
    )
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)


def show_income_profit_chart(merged_df: pd.DataFrame) -> None:
    """营业收入、净利润趋势折线图。"""
    revenue_col = find_column(merged_df, "revenue")
    profit_col = find_column(merged_df, "net_profit")
    if merged_df.empty or revenue_col is None or profit_col is None:
        st.info("缺少营业收入或净利润，无法绘制趋势图。")
        return
    chart_df = merged_df[["年份", revenue_col, profit_col]].rename(
        columns={revenue_col: "营业收入", profit_col: "净利润"}
    )
    fig = px.line(
        chart_df,
        x="年份",
        y=["营业收入", "净利润"],
        markers=True,
        title="营业收入、净利润趋势",
        labels={"value": "金额", "variable": "指标"},
        color_discrete_sequence=["#2563eb", "#10b981"],
    )
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)


def show_cashflow_profit_chart(merged_df: pd.DataFrame) -> None:
    """经营现金流与净利润对比图。"""
    profit_col = find_column(merged_df, "net_profit")
    ocf_col = find_column(merged_df, "operating_cash_flow")
    if merged_df.empty or profit_col is None or ocf_col is None:
        st.info("缺少净利润或经营现金流，无法绘制对比图。")
        return
    chart_df = merged_df[["年份", profit_col, ocf_col]].rename(
        columns={profit_col: "净利润", ocf_col: "经营活动现金流量净额"}
    )
    fig = px.bar(
        chart_df,
        x="年份",
        y=["净利润", "经营活动现金流量净额"],
        barmode="group",
        title="经营现金流与净利润对比",
        labels={"value": "金额", "variable": "指标"},
        color_discrete_sequence=["#10b981", "#2563eb"],
    )
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)


def show_risk_count_chart(risks_df: pd.DataFrame) -> None:
    """风险红旗数量统计图。"""
    if risks_df.empty or "风险等级" not in risks_df.columns:
        st.info("暂无风险统计。")
        return
    real = risks_df[~risks_df["风险名称"].isin(["未触发重大红旗", "数据不足"])].copy()
    if real.empty:
        real = pd.DataFrame({"风险等级": ["低"], "数量": [0]})
    else:
        real = real.groupby("风险等级", as_index=False).size().rename(columns={"size": "数量"})
    fig = px.bar(
        real,
        x="风险等级",
        y="数量",
        title="风险红旗数量统计",
        color="风险等级",
        color_discrete_map={"高": "#ef4444", "中": "#f59e0b", "低": "#10b981"},
    )
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)


def show_score_gauge(score: float, rating: str) -> None:
    """财务健康评分仪表盘。"""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(score),
            title={"text": f"财务健康评分：{rating}"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2563eb"},
                "steps": [
                    {"range": [0, 60], "color": "rgba(239,68,68,.22)"},
                    {"range": [60, 80], "color": "rgba(245,158,11,.22)"},
                    {"range": [80, 100], "color": "rgba(16,185,129,.22)"},
                ],
                "threshold": {"line": {"color": "#1a1a2e", "width": 3}, "value": float(score)},
            },
        )
    )
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
