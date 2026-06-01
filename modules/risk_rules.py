"""财务风险红旗识别模块。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from modules.financial_metrics import find_column


@st.cache_data(show_spinner=False)
def identify_risk_flags(metrics_df: pd.DataFrame, merged_df: pd.DataFrame) -> list[dict[str, Any]]:
    """根据六类规则识别财务风险红旗。"""
    risks: list[dict[str, Any]] = []
    if metrics_df.empty or merged_df.empty:
        return [
            _risk(
                "数据不足",
                "低",
                "缺少可用于规则识别的财务数据。",
                "指标表或合并报表为空。",
                "请上传利润表、资产负债表和现金流量表后重新分析。",
            )
        ]

    year = latest_year(metrics_df)
    revenue_col = find_column(merged_df, "revenue")
    net_profit_col = find_column(merged_df, "net_profit")
    ocf_col = find_column(merged_df, "operating_cash_flow")
    ar_col = find_column(merged_df, "accounts_receivable")
    inventory_col = find_column(merged_df, "inventory")

    # 规则1：利润质量风险。
    if net_profit_col and ocf_col:
        net_profit_growth = pct_change(merged_df[net_profit_col])
        ocf_growth = pct_change(merged_df[ocf_col])
        latest_profit_growth = latest_valid(net_profit_growth)
        latest_ocf_growth = latest_valid(ocf_growth)
        if latest_profit_growth is not None and latest_ocf_growth is not None:
            if latest_profit_growth > 0 and latest_ocf_growth < 0:
                risks.append(
                    _risk(
                        "利润质量风险",
                        "高",
                        "净利润增长未得到现金流支持，利润质量可能存在风险。",
                        f"{year} 年净利润增长率为 {latest_profit_growth:.2%}，经营现金流增长率为 {latest_ocf_growth:.2%}。",
                        "建议核查收入确认政策、应收账款回款、项目验收节奏和利润与现金流差异原因。",
                    )
                )

    # 规则2：应收账款风险。
    if revenue_col and ar_col:
        revenue_growth = pct_change(merged_df[revenue_col])
        ar_growth = pct_change(merged_df[ar_col])
        latest_revenue_growth = latest_valid(revenue_growth)
        latest_ar_growth = latest_valid(ar_growth)
        if latest_revenue_growth is not None and latest_ar_growth is not None:
            if latest_ar_growth > latest_revenue_growth + 0.10:
                risks.append(
                    _risk(
                        "应收账款风险",
                        "中",
                        "应收账款增长过快，可能存在回款压力或收入确认风险。",
                        f"{year} 年应收账款增长率为 {latest_ar_growth:.2%}，营业收入增长率为 {latest_revenue_growth:.2%}。",
                        "建议关注客户信用政策、账龄结构、坏账准备计提充分性和期后回款情况。",
                    )
                )

    # 规则3：偿债风险。
    if "资产负债率" in metrics_df:
        debt_ratio = pd.to_numeric(metrics_df["资产负债率"], errors="coerce")
        latest_debt = latest_valid(debt_ratio)
        if (latest_debt is not None and latest_debt > 0.70) or is_consecutive_rise(debt_ratio):
            level = "高" if latest_debt is not None and latest_debt > 0.70 else "中"
            evidence = f"{year} 年资产负债率为 {latest_debt:.2%}。" if latest_debt is not None else "资产负债率连续上升。"
            risks.append(
                _risk(
                    "偿债风险",
                    level,
                    "公司财务杠杆较高，偿债压力可能上升。",
                    evidence,
                    "建议关注短期债务规模、利息保障能力、融资成本和债务到期结构。",
                )
            )

    # 规则4：盈利能力下滑风险。
    margin_evidence: list[str] = []
    if "毛利率" in metrics_df and is_consecutive_decline(metrics_df["毛利率"]):
        margin_evidence.append("毛利率连续下降")
    if "净利率" in metrics_df and is_consecutive_decline(metrics_df["净利率"]):
        margin_evidence.append("净利率连续下降")
    if margin_evidence:
        risks.append(
            _risk(
                "盈利能力下滑风险",
                "中",
                "公司盈利能力存在下滑趋势。",
                "；".join(margin_evidence) + "。",
                "建议分析产品价格、原材料成本、期间费用率、竞争格局和低毛利业务占比变化。",
            )
        )

    # 规则5：现金流风险。
    if ocf_col:
        ocf = pd.to_numeric(merged_df[ocf_col], errors="coerce").dropna()
        if len(ocf) >= 2 and bool((ocf.tail(2) < 0).all()):
            risks.append(
                _risk(
                    "现金流风险",
                    "高",
                    "公司经营现金流持续承压。",
                    f"最近两年经营活动现金流量净额分别为 {ocf.tail(2).iloc[0]:,.0f}、{ocf.tail(2).iloc[1]:,.0f}。",
                    "建议关注销售回款、采购付款节奏、营运资本占用和现金流预测。",
                )
            )

    # 规则6：存货风险。
    if revenue_col and inventory_col:
        revenue_growth = pct_change(merged_df[revenue_col])
        inventory_growth = pct_change(merged_df[inventory_col])
        latest_revenue_growth = latest_valid(revenue_growth)
        latest_inventory_growth = latest_valid(inventory_growth)
        if latest_revenue_growth is not None and latest_inventory_growth is not None:
            if latest_inventory_growth > latest_revenue_growth + 0.10:
                risks.append(
                    _risk(
                        "存货风险",
                        "中",
                        "存货增长较快，可能存在存货积压或减值风险。",
                        f"{year} 年存货增长率为 {latest_inventory_growth:.2%}，营业收入增长率为 {latest_revenue_growth:.2%}。",
                        "建议关注存货结构、库龄、跌价准备计提和产品需求变化。",
                    )
                )

    if not risks:
        risks.append(
            _risk(
                "未触发重大红旗",
                "低",
                "基于当前样本数据，未触发系统预设的重大财务风险红旗。",
                "核心指标未达到预设风险阈值。",
                "仍需结合行业环境、审计意见、附注披露和更多年份数据综合判断。",
            )
        )
    return risks


def pct_change(series: pd.Series) -> pd.Series:
    """计算同比变化率。"""
    return pd.to_numeric(series, errors="coerce").pct_change(fill_method=None)


def latest_valid(series: pd.Series) -> float | None:
    """取最新非空数值。"""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return None
    return float(clean.iloc[-1])


def is_consecutive_decline(series: pd.Series, periods: int = 2) -> bool:
    """判断最近若干期是否连续下降。"""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < periods + 1:
        return False
    return bool((clean.tail(periods + 1).diff().dropna() < 0).all())


def is_consecutive_rise(series: pd.Series, periods: int = 2) -> bool:
    """判断最近若干期是否连续上升。"""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < periods + 1:
        return False
    return bool((clean.tail(periods + 1).diff().dropna() > 0).all())


def latest_year(metrics_df: pd.DataFrame) -> str:
    """获取最新年份文本。"""
    if metrics_df.empty or "年份" not in metrics_df.columns:
        return "最新年度"
    years = pd.to_numeric(metrics_df["年份"], errors="coerce").dropna()
    return str(int(years.max())) if not years.empty else "最新年度"


def _risk(name: str, level: str, reason: str, evidence: str, suggestion: str) -> dict[str, str]:
    return {
        "风险名称": name,
        "风险等级": level,
        "触发原因": reason,
        "对应指标证据": evidence,
        "AI解释建议": suggestion,
    }


def risks_to_dataframe(risks: list[dict[str, Any]]) -> pd.DataFrame:
    """将风险列表转为 DataFrame。"""
    return pd.DataFrame(risks)
