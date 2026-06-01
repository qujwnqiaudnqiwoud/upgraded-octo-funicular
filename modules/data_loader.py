"""数据读取与预处理模块。

负责读取用户上传的 Excel/CSV/PDF/TXT 文件，并提供内置样例数据。
所有读取函数都返回友好的错误文本，避免 Streamlit 页面因文件问题中断。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


TABLE_EXTENSIONS = {".csv", ".xlsx", ".xls"}
TEXT_EXTENSIONS = {".txt", ".pdf"}
YEAR_ALIASES = {"年份", "年度", "year", "Year", "报告期"}


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """清理字段名前后空格，保留中文字段原貌。"""
    result = df.copy()
    result.columns = [str(col).strip() for col in result.columns]
    return result


def read_table_file(file: Any) -> tuple[pd.DataFrame, str | None]:
    """读取上传的 CSV 或 Excel 文件。"""
    if file is None:
        return pd.DataFrame(), "未上传文件"

    suffix = Path(getattr(file, "name", "")).suffix.lower()
    if suffix not in TABLE_EXTENSIONS:
        return pd.DataFrame(), f"不支持的表格格式：{suffix or '未知'}"

    try:
        if suffix == ".csv":
            try:
                file.seek(0)
                df = pd.read_csv(file)
            except UnicodeDecodeError:
                file.seek(0)
                df = pd.read_csv(file, encoding="gbk")
        else:
            file.seek(0)
            df = pd.read_excel(file)
    except Exception as exc:
        return pd.DataFrame(), f"文件读取失败：{exc}"

    return clean_columns(df), None


def read_text_file(file: Any) -> tuple[str, str | None]:
    """读取 TXT/PDF 年报文本。PDF 优先使用 pdfplumber，失败后尝试 PyMuPDF。"""
    if file is None:
        return "", "未上传文件"

    suffix = Path(getattr(file, "name", "")).suffix.lower()
    if suffix not in TEXT_EXTENSIONS:
        return "", f"不支持的年报格式：{suffix or '未知'}"

    try:
        if suffix == ".txt":
            raw = file.read()
            if isinstance(raw, bytes):
                try:
                    return raw.decode("utf-8"), None
                except UnicodeDecodeError:
                    return raw.decode("gbk", errors="ignore"), None
            return str(raw), None

        return read_pdf_text(file)
    except Exception as exc:
        return "", f"年报读取失败：{exc}"


@st.cache_data(show_spinner="正在解析年报 PDF...")
def _cached_read_pdf(file_bytes: bytes, max_pages: int) -> tuple[str, str | None]:
    """缓存 PDF 文本提取结果。"""
    # PyMuPDF 优先，速度远快于 pdfplumber
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc[:max_pages]).strip()
        doc.close()
        if text:
            return text, None
        return "", "PDF 未提取到可用文本"
    except Exception:
        pass

    # pdfplumber 作为备选
    try:
        import pdfplumber
        from io import BytesIO
        text_parts: list[str] = []
        with pdfplumber.open(BytesIO(file_bytes)) as pdf:
            for page in pdf.pages[:max_pages]:
                text_parts.append(page.extract_text() or "")
        text = "\n".join(text_parts).strip()
        return text, None if text else "PDF 未提取到可用文本"
    except Exception as exc:
        return "", f"PDF 文本提取失败，请确认已安装 pdfplumber 或 pymupdf：{exc}"


def read_pdf_text(file: Any, max_pages: int = 200) -> tuple[str, str | None]:
    """从 PDF 提取前若干页文本。"""
    try:
        file.seek(0)
    except Exception:
        pass
    file_bytes = file.read()
    return _cached_read_pdf(file_bytes, max_pages)


@st.cache_data(show_spinner=False)
def load_sample_data(base_dir: str | Path) -> dict[str, Any]:
    """读取项目内置示例数据。"""
    sample_dir = Path(base_dir) / "sample_data"
    return {
        "income": clean_columns(pd.read_csv(sample_dir / "income_statement.csv")),
        "balance": clean_columns(pd.read_csv(sample_dir / "balance_sheet.csv")),
        "cash": clean_columns(pd.read_csv(sample_dir / "cash_flow.csv")),
        "annual_report_text": (sample_dir / "annual_report.txt").read_text(encoding="utf-8"),
    }


@st.cache_data(show_spinner=False)
def get_data_profile(df: pd.DataFrame) -> dict[str, Any]:
    """生成数据预览信息：行列、字段、年份范围和缺失值。"""
    if df.empty:
        return {
            "rows": 0,
            "columns": [],
            "year_range": "未识别",
            "missing_cells": 0,
            "missing_columns": [],
        }

    year_col = find_year_column(df)
    if year_col:
        years = pd.to_numeric(df[year_col], errors="coerce").dropna()
        year_range = f"{int(years.min())} - {int(years.max())}" if not years.empty else "未识别"
    else:
        year_range = "未识别"

    missing_columns = [str(col) for col in df.columns[df.isna().any()].tolist()]
    return {
        "rows": int(len(df)),
        "columns": [str(col) for col in df.columns.tolist()],
        "year_range": year_range,
        "missing_cells": int(df.isna().sum().sum()),
        "missing_columns": missing_columns,
    }


def find_year_column(df: pd.DataFrame) -> str | None:
    """识别年份字段。"""
    normalized = {str(col).strip(): col for col in df.columns}
    for alias in YEAR_ALIASES:
        if alias in normalized:
            return str(normalized[alias])
    return None


@st.cache_data(show_spinner=False)
def prepare_numeric_table(df: pd.DataFrame) -> pd.DataFrame:
    """将年份外字段尽量转换为数值，便于后续指标计算。"""
    if df.empty:
        return df.copy()

    result = clean_columns(df)
    year_col = find_year_column(result)
    for col in result.columns:
        if col == year_col:
            result[col] = pd.to_numeric(result[col], errors="coerce")
            continue

        series = (
            result[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("，", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.strip()
        )
        result[col] = pd.to_numeric(series, errors="coerce")
    return result
