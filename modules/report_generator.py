"""Markdown 分析报告生成模块。"""

from __future__ import annotations

from typing import Any

import pandas as pd


DISCLAIMER = "本系统生成内容仅用于课程学习与研究展示，不构成任何投资建议。"


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    """将 DataFrame 转为 Markdown，缺少 tabulate 时降级为纯文本。"""
    if df.empty:
        return "暂无数据"
    try:
        return df.head(max_rows).to_markdown(index=False)
    except Exception:
        return f"```text\n{df.head(max_rows).to_string(index=False)}\n```"


def ensure_disclaimer(text: str) -> str:
    """确保报告包含免责声明。"""
    if "不构成任何投资建议" in text:
        return text
    return f"{text}\n\n> 免责声明：{DISCLAIMER}\n"


def generate_markdown_report(
    company_name: str,
    metrics_display_df: pd.DataFrame,
    risks_df: pd.DataFrame,
    annual_summary: str,
    financial_analysis: str,
    risk_analysis: str,
    multi_role_analysis: str,
    rating_report: str,
    score_result: dict[str, Any],
    frontier_df: pd.DataFrame | None = None,
    benchmark_df: pd.DataFrame | None = None,
) -> str:
    """生成完整 Markdown 格式分析报告。"""
    dimension_scores = score_result.get("维度得分", {})
    dimension_text = "\n".join(f"- {name}：{score} 分" for name, score in dimension_scores.items())
    company = company_name.strip() if company_name else "示例科技股份有限公司"
    total_score = score_result.get("总分", "无法判断")
    final_rating = score_result.get("最终评级", "无法判断")

    report = f"""# FinSight AI 上市公司智能财务分析报告

## 一、公司概况

分析对象：{company}

本报告基于上传或内置示例财务报表、年报文本、规则识别结果和大模型分析结果自动生成。

## 二、财务指标分析

### 关键指标表

{dataframe_to_markdown(metrics_display_df)}

### AI 财务解释

{financial_analysis or "尚未生成。"}

## 三、风险红旗识别

{dataframe_to_markdown(risks_df)}

### AI 风险解释

{risk_analysis or "尚未生成。"}

## 四、年报摘要

{annual_summary or "尚未生成。"}

## 五、金融财会前沿分析

### 前沿关注点

{dataframe_to_markdown(frontier_df if frontier_df is not None else pd.DataFrame())}

### 行业基准对标

{dataframe_to_markdown(benchmark_df if benchmark_df is not None else pd.DataFrame())}

## 六、多角色分析

{multi_role_analysis or "尚未生成。"}

## 七、股票评级

- 财务健康总分：{total_score}
- 系统规则评级：{final_rating}

### 维度得分

{dimension_text or "暂无评分。"}

### AI 评级报告

{rating_report or "尚未生成。"}

## 八、投资建议

本系统基于课程示例规则给出的结论为：{final_rating}。该结论仅反映财务指标、风险红旗和文本摘要的综合评分结果，未纳入实时股价、估值水平、行业周期、宏观环境和投资者风险偏好。

## 九、风险提示

{score_result.get("风险提示", DISCLAIMER)}

## 十、免责声明

{DISCLAIMER}
"""
    return ensure_disclaimer(report)
