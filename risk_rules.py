# risk_rules.py
import pandas as pd
import numpy as np

# 医学异常判定规则（可按论文/临床标准微调）
RULES = {
    "RIDAGEYR":     {"name": "年龄",         "check": lambda v: v >= 65,         "normal": "< 65",          "desc": "年龄 ≥ 65 岁",              "level": "中"},
    "SBP_mean":     {"name": "收缩压",       "check": lambda v: v >= 140,        "normal": "< 140 mmHg",    "desc": "SBP ≥ 140 mmHg",            "level": "高"},
    "DBP_mean":     {"name": "舒张压",       "check": lambda v: v >= 90,         "normal": "< 90 mmHg",     "desc": "DBP ≥ 90 mmHg",             "level": "高"},
    "BMXBMI":       {"name": "BMI",          "check": lambda v: v >= 28,         "normal": "18.5–23.9",     "desc": "BMI ≥ 28（肥胖）",           "level": "中"},
    "WHtR":         {"name": "腰高比",       "check": lambda v: v >= 0.5,        "normal": "< 0.5",         "desc": "WHtR ≥ 0.5（中心性肥胖）",   "level": "中"},
    "LBXGLU":       {"name": "空腹血糖",     "check": lambda v: v >= 126,        "normal": "< 100 mg/dL",   "desc": "FPG ≥ 126 mg/dL",           "level": "高"},
    "LBXGH":        {"name": "糖化血红蛋白", "check": lambda v: v >= 6.5,        "normal": "< 5.7%",        "desc": "HbA1c ≥ 6.5%",              "level": "高"},
    "LBXTC":        {"name": "总胆固醇",     "check": lambda v: v >= 240,        "normal": "< 200 mg/dL",   "desc": "TC ≥ 240 mg/dL",            "level": "中"},
    "LBDHDD":       {"name": "HDL-C",        "check": lambda v: v < 40,          "normal": "≥ 40 mg/dL",    "desc": "HDL-C < 40 mg/dL",          "level": "中"},
    "LBDLDL":       {"name": "LDL-C",        "check": lambda v: v >= 130,        "normal": "< 100 mg/dL",   "desc": "LDL-C ≥ 130 mg/dL",         "level": "高"},
    "LBXTLG":       {"name": "甘油三酯",     "check": lambda v: v >= 150,        "normal": "< 150 mg/dL",   "desc": "TG ≥ 150 mg/dL",            "level": "中"},
    "LBXHSCRP":     {"name": "高敏CRP",      "check": lambda v: v >= 3.0,        "normal": "< 1.0 mg/L",    "desc": "hs-CRP ≥ 3.0 mg/L",         "level": "中"},
    "eGFR":         {"name": "eGFR",         "check": lambda v: v < 60,          "normal": "≥ 90",          "desc": "eGFR < 60（肾功能下降）",    "level": "高"},
    "Sleep_hours":  {"name": "睡眠时长",     "check": lambda v: v < 6 or v > 9,  "normal": "7–8 h",         "desc": "睡眠 <6h 或 >9h",           "level": "低"},
    "PA_days":      {"name": "体力活动天数", "check": lambda v: v < 3,           "normal": "≥ 3 天/周",     "desc": "活动 < 3 天/周",            "level": "低"},
    "SMQ020":       {"name": "吸烟史",       "check": lambda v: v == 1,          "normal": "未吸烟",        "desc": "吸过 ≥ 100 支",             "level": "中"},
    "SMQ040":       {"name": "当前吸烟",     "check": lambda v: v in (1, 2),     "normal": "不吸烟",        "desc": "当前吸烟",                  "level": "中"},
    "hypertension": {"name": "高血压",       "check": lambda v: v == 1,          "normal": "无",            "desc": "已有高血压",                "level": "高"},
    "diabetes":     {"name": "糖尿病",       "check": lambda v: v == 1,          "normal": "无",            "desc": "已有糖尿病",                "level": "高"},
}

FEATURE_NAME_MAP = {
    "RIDAGEYR": "年龄",
    "female": "女性",
    "RIDRETH1": "种族/族裔",
    "INDFMPIR": "家庭收入贫困比",
    "SMQ020": "吸烟史",
    "SMQ040": "当前吸烟频率",
    "BMXBMI": "BMI",
    "Sleep_hours": "睡眠时长",
    "PA_days": "体力活动天数",
    "SBP_mean": "平均收缩压",
    "DBP_mean": "平均舒张压",
    "WHtR": "腰高比",
    "LBXGLU": "空腹血糖",
    "LBXGH": "糖化血红蛋白",
    "LBXTC": "总胆固醇",
    "LBDHDD": "HDL-C",
    "LBDLDL": "LDL-C",
    "LBXTLG": "甘油三酯",
    "LBXHSCRP": "高敏CRP",
    "hypertension": "高血压",
    "diabetes": "糖尿病",
    "eGFR": "eGFR",
}


def get_risk_flags(row, rules=RULES):
    """返回单个样本的逐项指标判定表（异常在前，严重度 高→中→低）"""
    out = []
    for col, r in rules.items():
        if col not in row.index:
            continue
        v = row[col]
        if pd.isna(v):
            continue
        try:
            bad = bool(r["check"](float(v)))
        except Exception:
            bad = False
        out.append({
            "变量": col,
            "指标": r["name"],
            "当前值": round(float(v), 3),
            "正常参考": r["normal"],
            "异常标准": r["desc"],
            "严重度": r["level"],
            "是否异常": bad,
            "状态": "⚠️ 异常" if bad else "✅ 正常",
        })
    order = {"高": 0, "中": 1, "低": 2}
    out.sort(key=lambda x: (not x["是否异常"], order.get(x["严重度"], 9)))
    return out


def summarize_bad(flags):
    bad = [f for f in flags if f["是否异常"]]
    if not bad:
        return "无明显异常指标"
    return "；".join(f"{f['指标']}={f['当前值']}({f['异常标准']})" for f in bad)