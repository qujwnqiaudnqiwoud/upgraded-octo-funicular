"""金融财会前沿分析模块。

这些功能面向课程展示中的“行业前沿需求”：可解释杜邦拆解、盈余管理代理信号、
ESG/可持续披露扫描、行业基准对标、现金流压力测试和审计重点科目提示。
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from modules.financial_metrics import find_column


BENCHMARKS = {
    "智能制造/工业软件（示例）": {
        "毛利率": 0.35,
        "净利率": 0.12,
        "资产负债率": 0.55,
        "经营现金流/净利润": 1.0,
        "应收账款周转率": 4.0,
        "存货周转率": 3.0,
    },
    "消费制造（示例）": {
        "毛利率": 0.30,
        "净利率": 0.08,
        "资产负债率": 0.50,
        "经营现金流/净利润": 1.1,
        "应收账款周转率": 6.0,
        "存货周转率": 4.5,
    },
    "平台型科技服务（示例）": {
        "毛利率": 0.45,
        "净利率": 0.15,
        "资产负债率": 0.45,
        "经营现金流/净利润": 1.2,
        "应收账款周转率": 5.0,
        "存货周转率": 0.0,
    },
}


@st.cache_data(show_spinner=False)
def calculate_dupont(metrics_df: pd.DataFrame, merged_df: pd.DataFrame) -> pd.DataFrame:
    """计算杜邦分析：净利率、总资产周转率、权益乘数和拆解 ROE。"""
    if metrics_df.empty or merged_df.empty:
        return pd.DataFrame()

    revenue_col = find_column(merged_df, "revenue")
    profit_col = find_column(merged_df, "net_profit")
    assets_col = find_column(merged_df, "total_assets")
    equity_col = find_column(merged_df, "equity")
    if not all([revenue_col, profit_col, assets_col, equity_col]):
        return pd.DataFrame()

    data = merged_df[["年份", revenue_col, profit_col, assets_col, equity_col]].copy()
    data = data.sort_values("年份")
    avg_assets = (data[assets_col] + data[assets_col].shift(1)) / 2
    avg_equity = (data[equity_col] + data[equity_col].shift(1)) / 2
    avg_assets = avg_assets.fillna(data[assets_col])
    avg_equity = avg_equity.fillna(data[equity_col])

    dupont = pd.DataFrame({"年份": data["年份"]})
    dupont["净利率"] = data[profit_col] / data[revenue_col].replace({0: pd.NA})
    dupont["总资产周转率"] = data[revenue_col] / avg_assets.replace({0: pd.NA})
    dupont["权益乘数"] = avg_assets / avg_equity.replace({0: pd.NA})
    dupont["杜邦ROE"] = dupont["净利率"] * dupont["总资产周转率"] * dupont["权益乘数"]
    return dupont


@st.cache_data(show_spinner=False)
def compare_with_benchmark(metrics_df: pd.DataFrame, benchmark_name: str) -> pd.DataFrame:
    """将最新年度指标与行业示例基准进行对标。"""
    if metrics_df.empty:
        return pd.DataFrame()
    benchmark = BENCHMARKS.get(benchmark_name, BENCHMARKS["智能制造/工业软件（示例）"])
    latest = metrics_df.sort_values("年份").iloc[-1]
    rows: list[dict[str, Any]] = []
    for metric, target in benchmark.items():
        value = latest.get(metric)
        if pd.isna(value):
            status = "数据缺失"
            gap_text = "无法判断"
        elif metric == "资产负债率":
            status = "优于基准" if float(value) <= target else "弱于基准"
            gap_text = f"{float(value) - target:+.2%}"
        else:
            status = "优于基准" if float(value) >= target else "弱于基准"
            gap_text = f"{float(value) - target:+.2f}" if "周转率" in metric else f"{float(value) - target:+.2%}"
        rows.append(
            {
                "指标": metric,
                "最新值": value,
                "行业基准": target,
                "差异": gap_text,
                "判断": status,
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def detect_frontier_signals(
    metrics_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    annual_report_text: str,
    risks: list[dict[str, Any]],
) -> pd.DataFrame:
    """输出前沿财会关注点和证据。"""
    rows = [
        earnings_management_signal(metrics_df),
        disclosure_quality_signal(merged_df),
        esg_signal(annual_report_text),
        audit_focus_signal(risks),
        cash_conversion_signal(metrics_df),
    ]
    return pd.DataFrame(rows)


def earnings_management_signal(metrics_df: pd.DataFrame) -> dict[str, str]:
    """用应收、毛利率和杠杆变化构造盈余管理代理信号。"""
    if metrics_df.empty or len(metrics_df) < 2:
        return signal("盈余管理代理信号", "资料不足", "可用年份不足。", "建议补充更多年份数据。")

    latest = metrics_df.sort_values("年份").iloc[-1]
    previous = metrics_df.sort_values("年份").iloc[-2]
    warnings: list[str] = []
    if _value(latest, "应收账款周转率") is not None and _value(previous, "应收账款周转率") is not None:
        if _value(latest, "应收账款周转率") < _value(previous, "应收账款周转率"):
            warnings.append("应收账款周转率下降")
    if _value(latest, "毛利率") is not None and _value(previous, "毛利率") is not None:
        if _value(latest, "毛利率") < _value(previous, "毛利率"):
            warnings.append("毛利率下滑")
    if _value(latest, "资产负债率") is not None and _value(previous, "资产负债率") is not None:
        if _value(latest, "资产负债率") > _value(previous, "资产负债率"):
            warnings.append("杠杆上升")

    if len(warnings) >= 3:
        level = "高关注"
    elif warnings:
        level = "中关注"
    else:
        level = "低关注"
    evidence = "、".join(warnings) if warnings else "未观察到明显代理信号。"
    return signal("盈余管理/舞弊代理信号", level, evidence, "结合收入确认、坏账准备、存货跌价准备和期后回款进一步核查。")


def disclosure_quality_signal(merged_df: pd.DataFrame) -> dict[str, str]:
    """模拟 XBRL/数字化披露质量检查。"""
    required = [
        "revenue",
        "cost",
        "net_profit",
        "total_assets",
        "total_liabilities",
        "equity",
        "current_assets",
        "current_liabilities",
        "accounts_receivable",
        "inventory",
        "operating_cash_flow",
    ]
    present = [name for name in required if find_column(merged_df, name)]
    ratio = len(present) / len(required) if required else 0
    if ratio >= 0.9:
        level = "高"
    elif ratio >= 0.7:
        level = "中"
    else:
        level = "低"
    return signal(
        "数据治理就绪度",
        level,
        f"核心字段覆盖率 {ratio:.0%}（{len(present)}/{len(required)}）。",
        "建议统一字段口径、保留来源表和计算链路，便于审计追溯与自动化报送。",
    )


def esg_signal(text: str) -> dict[str, str]:
    """扫描年报中的 ESG/气候与可持续披露词。"""
    keywords = ["ESG", "环境", "碳", "排放", "能耗", "绿色", "可持续", "社会责任", "治理"]
    hits = [word for word in keywords if word in text]
    if not text:
        level = "资料不足"
        evidence = "未上传年报文本。"
    elif hits:
        level = "已披露线索"
        evidence = "命中关键词：" + "、".join(hits)
    else:
        level = "披露不足"
        evidence = "年报文本中未识别到明显 ESG/气候披露关键词。"
    return signal("ESG/气候披露扫描", level, evidence, "建议补充碳排、能耗、供应链合规和治理结构信息。")


def audit_focus_signal(risks: list[dict[str, Any]]) -> dict[str, str]:
    """根据风险红旗映射审计重点科目。"""
    mapping = {
        "利润质量风险": "收入确认、合同资产、经营现金流",
        "应收账款风险": "应收账款、坏账准备、期后回款",
        "偿债风险": "短期借款、长期借款、利息费用",
        "盈利能力下滑风险": "营业成本、期间费用、毛利率",
        "现金流风险": "现金流量表、营运资本、银行流水",
        "存货风险": "存货、发出商品、跌价准备",
    }
    focus = [mapping.get(risk.get("风险名称", "")) for risk in risks if risk.get("风险名称") in mapping]
    focus = [item for item in focus if item]
    evidence = "；".join(focus) if focus else "未触发明确审计重点映射。"
    level = "重点关注" if focus else "常规关注"
    return signal("智能审计重点科目", level, evidence, "适合在答辩中展示 AI 辅助审计计划和风险导向审计思路。")


def cash_conversion_signal(metrics_df: pd.DataFrame) -> dict[str, str]:
    """判断利润转现金能力。"""
    if metrics_df.empty:
        return signal("利润转现金能力", "资料不足", "缺少指标。", "请补充现金流量表。")
    latest = metrics_df.sort_values("年份").iloc[-1]
    ratio = _value(latest, "经营现金流/净利润")
    if ratio is None:
        return signal("利润转现金能力", "资料不足", "经营现金流/净利润无法计算。", "请补充经营活动现金流量净额。")
    if ratio >= 1:
        level = "较强"
    elif ratio >= 0.7:
        level = "一般"
    else:
        level = "偏弱"
    return signal("利润转现金能力", level, f"最新年度经营现金流/净利润为 {ratio:.2f}。", "建议结合回款周期、供应商付款节奏和项目验收周期解释差异。")


@st.cache_data(show_spinner=False)
def run_cashflow_stress_test(
    metrics_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    revenue_change: float,
    margin_change: float,
    collection_change: float,
    debt_cost_change: float,
) -> dict[str, Any]:
    """现金流压力测试，参数均为比例或百分点变化。"""
    if metrics_df.empty or merged_df.empty:
        return {"压力等级": "资料不足", "说明": "缺少财务数据，无法压力测试。"}

    latest_metrics = metrics_df.sort_values("年份").iloc[-1]
    latest_data = merged_df.sort_values("年份").iloc[-1]
    revenue_col = find_column(merged_df, "revenue")
    profit_col = find_column(merged_df, "net_profit")
    ocf_col = find_column(merged_df, "operating_cash_flow")
    debt_col = find_column(merged_df, "total_liabilities")

    revenue = _raw_value(latest_data, revenue_col)
    profit = _raw_value(latest_data, profit_col)
    ocf = _raw_value(latest_data, ocf_col)
    debt = _raw_value(latest_data, debt_col)
    net_margin = _value(latest_metrics, "净利率")
    if revenue is None or profit is None or ocf is None or debt is None or net_margin is None:
        return {"压力等级": "资料不足", "说明": "收入、利润、现金流或负债字段缺失。"}

    projected_revenue = revenue * (1 + revenue_change)
    projected_profit = projected_revenue * max(net_margin + margin_change, -1)
    collection_impact = revenue * collection_change
    finance_cost_impact = debt * debt_cost_change
    projected_ocf = ocf + collection_impact - finance_cost_impact
    projected_ratio = projected_ocf / projected_profit if projected_profit else None

    if projected_ocf < 0 or (projected_ratio is not None and projected_ratio < 0.3):
        pressure = "高压力"
    elif projected_ratio is not None and projected_ratio < 0.7:
        pressure = "中压力"
    else:
        pressure = "低压力"

    return {
        "压力等级": pressure,
        "收入情景": projected_revenue,
        "利润情景": projected_profit,
        "经营现金流情景": projected_ocf,
        "经营现金流/净利润情景": projected_ratio,
        "说明": "该压力测试为课程展示模型，未替代正式预算、估值或审计程序。",
    }


def signal(topic: str, level: str, evidence: str, suggestion: str) -> dict[str, str]:
    return {"前沿关注点": topic, "判断": level, "证据": evidence, "建议": suggestion}


def _value(row: pd.Series, name: str) -> float | None:
    value = row.get(name)
    if value is None or pd.isna(value):
        return None
    return float(value)


def _raw_value(row: pd.Series, col: str | None) -> float | None:
    if col is None:
        return None
    value = row.get(col)
    if value is None or pd.isna(value):
        return None
    return float(value)
