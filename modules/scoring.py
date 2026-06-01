"""可解释财务评分模块。"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


DISCLAIMER = "本系统基于公开财务数据自动生成分析内容，仅供参考，不构成任何投资建议。"

MAX_SCORES = {
    "盈利能力": 25,
    "成长能力": 20,
    "现金流质量": 20,
    "偿债能力": 15,
    "年报文本风险": 10,
    "风险红旗数量": 10,
}


@st.cache_data(show_spinner=False)
def calculate_financial_score(
    metrics_df: pd.DataFrame,
    risks: list[dict[str, Any]],
    annual_report_text: str = "",
) -> dict[str, Any]:
    """计算 100 分制财务健康评分，并给出规则评级。"""
    if metrics_df.empty:
        return {
            "总分": 0.0,
            "最终评级": "减持",
            "维度得分": {name: 0.0 for name in MAX_SCORES},
            "评分解释": "缺少可计算财务指标，无法形成有效评分。",
            "风险提示": f"数据不足，评级可靠性较低。{DISCLAIMER}",
        }

    latest = metrics_df.sort_values("年份").iloc[-1]
    dimension_scores = {
        "盈利能力": score_profitability(latest),
        "成长能力": score_growth(latest),
        "现金流质量": score_cashflow(latest),
        "偿债能力": score_solvency(latest),
        "年报文本风险": score_annual_text(annual_report_text),
        "风险红旗数量": score_risk_flags(risks),
    }
    total = round(float(sum(dimension_scores.values())), 1)
    rating = rating_from_score(total)

    return {
        "总分": total,
        "最终评级": rating,
        "维度得分": dimension_scores,
        "评分解释": build_score_explanation(dimension_scores, risks),
        "风险提示": f"评分模型未纳入实时股价、估值水平、行业周期和投资者风险偏好。{DISCLAIMER}",
    }


def rating_from_score(score: float) -> str:
    """按分数映射增持 / 中性 / 减持。"""
    if score >= 80:
        return "增持"
    if score >= 60:
        return "中性"
    return "减持"


def get_value(row: pd.Series, metric_name: str) -> float | None:
    """安全读取指标值。"""
    value = row.get(metric_name)
    if value is None or pd.isna(value):
        return None
    return float(value)


def range_score(value: float | None, thresholds: list[tuple[float, float]], missing_score: float) -> float:
    """按阈值评分，缺失时给保守分。"""
    if value is None:
        return missing_score
    for threshold, score in thresholds:
        if value >= threshold:
            return score
    return 0.0


def score_profitability(row: pd.Series) -> float:
    """盈利能力：25 分。"""
    score = 0.0
    score += range_score(get_value(row, "毛利率"), [(0.35, 7), (0.25, 5), (0.15, 3)], 2.0)
    score += range_score(get_value(row, "净利率"), [(0.15, 6), (0.08, 4), (0.03, 2)], 1.5)
    score += range_score(get_value(row, "ROE"), [(0.15, 7), (0.08, 5), (0.03, 3)], 2.0)
    score += range_score(get_value(row, "ROA"), [(0.08, 5), (0.04, 3), (0.01, 1)], 1.0)
    return round(min(score, MAX_SCORES["盈利能力"]), 1)


def score_growth(row: pd.Series) -> float:
    """成长能力：20 分。"""
    score = 0.0
    score += range_score(get_value(row, "营业收入增长率"), [(0.15, 10), (0.05, 7), (0, 4)], 3.0)
    score += range_score(get_value(row, "净利润增长率"), [(0.15, 10), (0.05, 7), (0, 4)], 3.0)
    return round(min(score, MAX_SCORES["成长能力"]), 1)


def score_cashflow(row: pd.Series) -> float:
    """现金流质量：20 分。"""
    ratio = get_value(row, "经营现金流/净利润")
    if ratio is None:
        return 6.0
    if ratio >= 1.2:
        return 20.0
    if ratio >= 1.0:
        return 17.0
    if ratio >= 0.7:
        return 13.0
    if ratio >= 0:
        return 8.0
    return 2.0


def score_solvency(row: pd.Series) -> float:
    """偿债能力：15 分。"""
    debt = get_value(row, "资产负债率")
    current = get_value(row, "流动比率")
    quick = get_value(row, "速动比率")
    score = 0.0

    if debt is None:
        score += 2.0
    elif debt <= 0.45:
        score += 7.0
    elif debt <= 0.60:
        score += 5.0
    elif debt <= 0.70:
        score += 3.0
    else:
        score += 1.0

    score += range_score(current, [(1.5, 4), (1.0, 3), (0.8, 1.5)], 1.0)
    score += range_score(quick, [(1.0, 4), (0.8, 3), (0.5, 1.5)], 1.0)
    return round(min(score, MAX_SCORES["偿债能力"]), 1)


def score_annual_text(text: str) -> float:
    """年报文本风险：10 分。风险词越多，得分越低。支持简繁体。"""
    if not text:
        return 6.0
    risk_words = [
        "诉讼", "訴訟",
        "减值", "減值",
        "亏损", "虧損",
        "处罚", "處罰",
        "退市",
        "流动性", "流動性",
        "违约", "違約",
        "重大不确定", "重大不確定",
        "依赖", "依賴",
        "回款",
        "跌价", "跌價",
    ]
    count = sum(text.count(word) for word in risk_words)
    if count == 0:
        return 10.0
    if count <= 2:
        return 8.0
    if count <= 5:
        return 5.0
    return 2.0


def score_risk_flags(risks: list[dict[str, Any]]) -> float:
    """风险红旗数量：10 分。高风险扣 4，中风险扣 2，低风险扣 1。"""
    valid = [
        risk
        for risk in risks
        if risk.get("风险名称") not in {"未触发重大红旗", "数据不足"}
    ]
    high = sum(1 for risk in valid if risk.get("风险等级") == "高")
    medium = sum(1 for risk in valid if risk.get("风险等级") == "中")
    low = max(len(valid) - high - medium, 0)
    penalty = high * 4 + medium * 2 + low
    return float(max(0, MAX_SCORES["风险红旗数量"] - penalty))


def build_score_explanation(scores: dict[str, float], risks: list[dict[str, Any]]) -> str:
    """生成评分解释。"""
    risk_names = [
        risk.get("风险名称", "")
        for risk in risks
        if risk.get("风险名称") not in {"未触发重大红旗", "数据不足"}
    ]
    risk_text = "、".join(risk_names) if risk_names else "未触发重大风险红旗"
    dimension_text = "；".join(
        f"{name}{score:g}/{MAX_SCORES.get(name, 10)}" for name, score in scores.items()
    )
    return f"维度得分为：{dimension_text}。风险规则结果：{risk_text}。"
