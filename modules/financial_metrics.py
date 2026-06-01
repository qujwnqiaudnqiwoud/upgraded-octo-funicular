"""财务指标计算模块。

以中文财报字段为主，同时兼容常见英文或近义字段。字段缺失时返回 NaN
和中文缺失原因，页面会展示“无法计算”而不是抛出异常。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from modules.data_loader import find_year_column, prepare_numeric_table


FIELD_ALIASES: dict[str, list[str]] = {
    "year": ["年份", "年度", "报告期", "year", "Year"],
    "revenue": ["营业收入", "主营业务收入", "收入", "Revenue", "Operating Revenue"],
    "cost": ["营业成本", "主营业务成本", "成本", "Cost", "Operating Cost"],
    "net_profit": ["净利润", "归母净利润", "净利润合计", "Net Profit", "Profit"],
    "total_assets": ["资产总计", "总资产", "Total Assets"],
    "total_liabilities": ["负债合计", "总负债", "Total Liabilities"],
    "equity": ["所有者权益合计", "股东权益合计", "净资产", "Equity"],
    "current_assets": ["流动资产合计", "流动资产", "Current Assets"],
    "current_liabilities": ["流动负债合计", "流动负债", "Current Liabilities"],
    "accounts_receivable": ["应收账款", "应收账款及应收票据", "Accounts Receivable"],
    "inventory": ["存货", "Inventory"],
    "operating_cash_flow": ["经营活动现金流量净额", "经营现金流净额", "经营性现金流", "Operating Cash Flow"],
}

FIELD_LABELS = {
    "revenue": "营业收入",
    "cost": "营业成本",
    "net_profit": "净利润",
    "total_assets": "资产总计",
    "total_liabilities": "负债合计",
    "equity": "所有者权益合计",
    "current_assets": "流动资产合计",
    "current_liabilities": "流动负债合计",
    "accounts_receivable": "应收账款",
    "inventory": "存货",
    "operating_cash_flow": "经营活动现金流量净额",
}

METRIC_DEPENDENCIES: dict[str, list[str]] = {
    "毛利率": ["revenue", "cost"],
    "净利率": ["net_profit", "revenue"],
    "ROE": ["net_profit", "equity"],
    "ROA": ["net_profit", "total_assets"],
    "营业收入增长率": ["revenue"],
    "净利润增长率": ["net_profit"],
    "资产负债率": ["total_liabilities", "total_assets"],
    "流动比率": ["current_assets", "current_liabilities"],
    "速动比率": ["current_assets", "inventory", "current_liabilities"],
    "经营现金流/净利润": ["operating_cash_flow", "net_profit"],
    "应收账款周转率": ["revenue", "accounts_receivable"],
    "存货周转率": ["cost", "inventory"],
}

PERCENT_METRICS = {"毛利率", "净利率", "ROE", "ROA", "营业收入增长率", "净利润增长率", "资产负债率"}


def find_column(df: pd.DataFrame, logical_name: str) -> str | None:
    """根据逻辑字段名查找实际字段。"""
    if df.empty:
        return None
    aliases = FIELD_ALIASES.get(logical_name, [])
    normalized = {str(col).strip().lower(): str(col) for col in df.columns}
    for alias in aliases:
        if alias.lower() in normalized:
            return normalized[alias.lower()]
    return None


def _series(df: pd.DataFrame, logical_name: str) -> pd.Series:
    col = find_column(df, logical_name)
    if col is None:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce")


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """安全除法：分母为 0 时返回 NaN。"""
    return numerator / denominator.replace({0: np.nan})


@st.cache_data(show_spinner=False)
def merge_financial_tables(
    income_df: pd.DataFrame,
    balance_df: pd.DataFrame,
    cash_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """按年份合并利润表、资产负债表和现金流量表。"""
    warnings: list[str] = []
    tables: list[pd.DataFrame] = []

    for name, df in [("利润表", income_df), ("资产负债表", balance_df), ("现金流量表", cash_df)]:
        cleaned = prepare_numeric_table(df)
        year_col = find_column(cleaned, "year") or find_year_column(cleaned)
        if cleaned.empty or year_col is None:
            warnings.append(f"{name}缺少年份字段，相关指标可能无法计算。")
            continue

        cleaned = cleaned.rename(columns={year_col: "年份"}).copy()
        cleaned["年份"] = pd.to_numeric(cleaned["年份"], errors="coerce")
        cleaned = cleaned.dropna(subset=["年份"])
        cleaned["年份"] = cleaned["年份"].astype(int)
        tables.append(cleaned)

    if not tables:
        return pd.DataFrame(), ["未识别到可用于计算的财务表格。"]

    merged = tables[0]
    for table in tables[1:]:
        merged = pd.merge(merged, table, on="年份", how="outer", suffixes=("", "_重复"))

    duplicated_cols = [col for col in merged.columns if str(col).endswith("_重复")]
    if duplicated_cols:
        merged = merged.drop(columns=duplicated_cols)

    return merged.sort_values("年份").reset_index(drop=True), warnings


@st.cache_data(show_spinner=False)
def calculate_financial_metrics(
    income_df: pd.DataFrame,
    balance_df: pd.DataFrame,
    cash_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, str]]:
    """计算核心财务指标。

    Returns:
        metrics_df: 按年份展示的指标表。
        merged_df: 合并后的财务数据。
        warnings: 表级别提示。
        missing_reasons: 指标缺失原因。
    """
    merged, warnings = merge_financial_tables(income_df, balance_df, cash_df)
    if merged.empty:
        return pd.DataFrame(), merged, warnings, {}

    revenue = _series(merged, "revenue")
    cost = _series(merged, "cost")
    net_profit = _series(merged, "net_profit")
    total_assets = _series(merged, "total_assets")
    total_liabilities = _series(merged, "total_liabilities")
    equity = _series(merged, "equity")
    current_assets = _series(merged, "current_assets")
    current_liabilities = _series(merged, "current_liabilities")
    accounts_receivable = _series(merged, "accounts_receivable")
    inventory = _series(merged, "inventory")
    operating_cash_flow = _series(merged, "operating_cash_flow")

    metrics = pd.DataFrame({"年份": merged["年份"]})
    metrics["毛利率"] = _safe_divide(revenue - cost, revenue)
    metrics["净利率"] = _safe_divide(net_profit, revenue)
    metrics["ROE"] = _safe_divide(net_profit, equity)
    metrics["ROA"] = _safe_divide(net_profit, total_assets)
    metrics["营业收入增长率"] = revenue.pct_change(fill_method=None)
    metrics["净利润增长率"] = net_profit.pct_change(fill_method=None)
    metrics["资产负债率"] = _safe_divide(total_liabilities, total_assets)
    metrics["流动比率"] = _safe_divide(current_assets, current_liabilities)
    metrics["速动比率"] = _safe_divide(current_assets - inventory, current_liabilities)
    metrics["经营现金流/净利润"] = _safe_divide(operating_cash_flow, net_profit)

    avg_ar = (accounts_receivable + accounts_receivable.shift(1)) / 2
    avg_inventory = (inventory + inventory.shift(1)) / 2
    metrics["应收账款周转率"] = _safe_divide(revenue, avg_ar.fillna(accounts_receivable))
    metrics["存货周转率"] = _safe_divide(cost, avg_inventory.fillna(inventory))

    missing_reasons = build_missing_reasons(metrics, merged)
    return metrics, merged, warnings, missing_reasons


@st.cache_data(show_spinner=False)
def build_missing_reasons(metrics_df: pd.DataFrame, merged_df: pd.DataFrame) -> dict[str, str]:
    """生成每个缺失指标的友好说明。"""
    reasons: dict[str, str] = {}
    if metrics_df.empty:
        return reasons

    missing_fields = {
        logical: FIELD_LABELS.get(logical, logical)
        for logical in FIELD_LABELS
        if find_column(merged_df, logical) is None
    }

    for metric, deps in METRIC_DEPENDENCIES.items():
        if metric not in metrics_df.columns:
            continue

        series = metrics_df[metric]
        if metric in {"营业收入增长率", "净利润增长率"}:
            # 首年增长率缺少上期基数是正常现象。
            effective_missing = series.iloc[1:].isna().any() if len(series) > 1 else False
            all_missing = series.iloc[1:].isna().all() if len(series) > 1 else True
        else:
            effective_missing = series.isna().any()
            all_missing = series.isna().all()

        if not effective_missing:
            continue

        missing_dep_labels = [missing_fields[dep] for dep in deps if dep in missing_fields]
        if missing_dep_labels:
            reason = "、".join(missing_dep_labels)
            if all_missing:
                reasons[metric] = f"{metric}因缺少字段：{reason}，暂无法计算。"
            else:
                reasons[metric] = f"{metric}部分年份因缺少字段或数据为空，无法计算。"
        elif all_missing:
            reasons[metric] = f"{metric}因相关数据缺失或分母为 0，暂无法计算。"
        else:
            reasons[metric] = f"{metric}部分年份因数据缺失或分母为 0，无法计算。"

    return reasons


@st.cache_data(show_spinner=False)
def format_metrics_for_display(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """将指标表格式化为适合页面展示的中文文本。"""
    if metrics_df.empty:
        return metrics_df

    result = metrics_df.copy()
    for col in result.columns:
        if col == "年份":
            continue
        if col in PERCENT_METRICS:
            result[col] = result[col].apply(lambda x: "无法计算" if pd.isna(x) else f"{x:.2%}")
        else:
            result[col] = result[col].apply(lambda x: "无法计算" if pd.isna(x) else f"{x:.2f}")
    return result


def latest_metric_snapshot(metrics_df: pd.DataFrame) -> dict[str, Any]:
    """提取最新年度指标快照。"""
    if metrics_df.empty:
        return {}
    latest = metrics_df.sort_values("年份").iloc[-1]
    return {str(key): latest[key] for key in metrics_df.columns}
