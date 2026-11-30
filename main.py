import base64
import io
import json
import os
import re
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from groq import Groq

# --- Page Config (MUST be the first Streamlit command) ---
st.set_page_config(
    page_title="Automated Data Analyzer", page_icon="📊", layout="wide"
)


# ==========================================
# STREAMLIT VERSION-SAFE DISPLAY HELPERS
# ==========================================
def _st_version():
  try:
    major, minor = st.__version__.split(".")[:2]
    return int(major), int(minor)
  except Exception:
    return (0, 0)


NEW_WIDTH_API = _st_version() >= (1, 50)


def show_df(data, **kwargs):
  if NEW_WIDTH_API:
    st.dataframe(data, width="stretch", **kwargs)
  else:
    st.dataframe(data, use_container_width=True, **kwargs)


def show_plot(fig):
  if NEW_WIDTH_API:
    st.plotly_chart(fig, width="stretch")
  else:
    st.plotly_chart(fig, use_container_width=True)


# --- Custom Animated Background (MP4 Loop + Dark Aesthetic Overlay) ---
@st.cache_data(show_spinner=False)
def _video_b64(path):
  with open(path, "rb") as f:
    return base64.b64encode(f.read()).decode()


def apply_aesthetic_background():
  mp4_path = "Dark.mp4"

  base_ui_css = """
/* Header */
[data-testid="stHeader"] {
    background: rgba(32, 201, 151, 0.75);
    color: white;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: rgba(18, 18, 30, 0.92);
    color: #f5f5f5;
}
[data-testid="stSidebar"] * {
    color: #f5f5f5 !important;
}

/* Titles & Text */
h1, h2, h3, h4, h5, h6 {
    color: #20c997;
    text-shadow: 1px 1px 4px rgba(0,0,0,0.8);
}
p, label, span {
    color: #ffffff !important;
    text-shadow: 1px 1px 3px rgba(0,0,0,0.7);
}

/* Buttons */
.stButton > button {
    background-color: #20c997;
    color: white;
    border-radius: 8px;
    font-weight: 600;
    padding: 8px 20px;
    border: none;
    transition: 0.3s;
    box-shadow: 2px 2px 6px rgba(0,0,0,0.5);
}
.stButton > button:hover {
    background-color: #ff6f61;
    transform: scale(1.04);
}

/* DataFrame & Containers */
.stDataFrame {
    background: rgba(20, 20, 40, 0.85);
    border-radius: 8px;
    padding: 10px;
}
"""

  if os.path.exists(mp4_path):
    mp4_b64 = _video_b64(mp4_path)
    html = f"""
<video autoplay loop muted playsinline style="
    position: fixed;
    right: 0;
    bottom: 0;
    min-width: 100%;
    min-height: 100%;
    z-index: -1;
    object-fit: cover;
    filter: brightness(0.45);
">
    <source src="data:video/mp4;base64,{mp4_b64}" type="video/mp4">
</video>
<style>
[data-testid="stAppViewContainer"], .stApp {{
    background: transparent !important;
    color: #f5f5f5;
}}
{base_ui_css}
</style>
"""
  else:
    html = f"""
<style>
[data-testid="stAppViewContainer"], .stApp {{
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: #f5f5f5;
}}
{base_ui_css}
</style>
"""

  st.markdown(html, unsafe_allow_html=True)


apply_aesthetic_background()

# --- Initialize Session State ---
_STATE_DEFAULTS = {
    "df": None,
    "df_original": None,
    "df_backup": None,
    "chat_history": [],
    "ai_summary": None,
    "cleaning_log": [],
    "ai_fix_report": None,
    "source_sig": None,
    "flash": None,
}
for _k, _v in _STATE_DEFAULTS.items():
  if _k not in st.session_state:
    st.session_state[_k] = _v


# ==========================================
# GENERAL HELPERS
# ==========================================
def flash(msg):
  st.session_state["flash"] = msg


def normalize_df(df):
  """Convert category columns to object so cleaning tools behave uniformly."""
  for c in df.select_dtypes(include="category").columns:
    df[c] = df[c].astype(object)
  return df


def load_data(uploaded_file):
  """Loads data from CSV or Excel file."""
  if uploaded_file.name.lower().endswith(".csv"):
    return normalize_df(pd.read_csv(uploaded_file))
  return normalize_df(pd.read_excel(uploaded_file))


def set_new_dataset(new_df, sig):
  st.session_state.update(
      df=new_df,
      df_original=new_df.copy(),
      df_backup=None,
      cleaning_log=[],
      ai_summary=None,
      chat_history=[],
      ai_fix_report=None,
      source_sig=sig,
  )


def commit(new_df, log_entries):
  """Saves an undo snapshot, updates the active dataset and appends to the log."""
  st.session_state["df_backup"] = st.session_state["df"].copy()
  st.session_state["df"] = new_df.reset_index(drop=True)
  st.session_state["ai_summary"] = None
  stamp = datetime.now().strftime("%H:%M:%S")
  st.session_state["cleaning_log"].extend(
      f"[{stamp}] {entry}" for entry in log_entries
  )


def get_num_cols(df):
  return df.select_dtypes(include="number").columns.tolist()


def get_cat_cols(df):
  return [
      c
      for c in df.columns
      if not pd.api.types.is_numeric_dtype(df[c])
      and not pd.api.types.is_datetime64_any_dtype(df[c])
  ]


def is_text_dtype(s):
  return s.dtype == object or pd.api.types.is_string_dtype(s)


def clean_llm_text(text):
  return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_json_loose(text):
  text = clean_llm_text(text)
  text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
  try:
    return json.loads(text)
  except json.JSONDecodeError:
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
      return json.loads(text[start : end + 1])
    raise


def _r(x, nd=3):
  try:
    if x is None or pd.isna(x):
      return None
    return round(float(x), nd)
  except Exception:
    return None


# ==========================================
# OUTLIER / CLEANING ENGINE
# ==========================================
def iqr_bounds(s, k=1.5):
  s = s.dropna()
  if s.empty:
    return np.nan, np.nan, np.nan, np.nan, np.nan
  q1, q3 = s.quantile(0.25), s.quantile(0.75)
  iqr = q3 - q1
  return q1, q3, iqr, q1 - k * iqr, q3 + k * iqr


def outlier_mask(s, k=1.5):
  *_, lo, hi = iqr_bounds(s, k)
  if pd.isna(lo):
    return pd.Series(False, index=s.index)
  return ((s < lo) | (s > hi)).fillna(False).astype(bool)


def treat_outliers(df, cols, method, k=1.5):
  """method: 'remove' | 'cap' | 'median'. Returns (new_df, log_lines)."""
  out = df.copy()
  log = []
  cols = [c for c in cols if c in out.columns and pd.api.types.is_numeric_dtype(out[c])]

  if method == "remove":
    combined = pd.Series(False, index=out.index)
    per_col = {}
    for c in cols:
      m = outlier_mask(out[c], k)
      per_col[c] = int(m.sum())
      combined |= m
    removed = int(combined.sum())
    if removed:
      out = out[~combined]
      detail = ", ".join(f"{c} ({n})" for c, n in per_col.items() if n)
      log.append(
          f"Removed {removed} rows containing outliers (IQR×{k}) — {detail}."
      )
    return out, log

  for c in cols:
    s = out[c]
    m = outlier_mask(s, k)
    n = int(m.sum())
    if n == 0:
      continue
    q1, q3, iqr, lo, hi = iqr_bounds(s, k)
    is_int = pd.api.types.is_integer_dtype(s)
    if method == "cap":
      lo_v, hi_v = (int(np.ceil(lo)), int(np.floor(hi))) if is_int else (lo, hi)
      out[c] = s.clip(lower=lo_v, upper=hi_v)
      log.append(
          f"Capped {n} outlier values in '{c}' to [{lo:.2f}, {hi:.2f}] (IQR×{k})."
      )
    elif method == "median":
      med = s.median()
      if is_int:
        med = int(round(med))
      out[c] = s.mask(m, med)
      log.append(
          f"Replaced {n} outlier values in '{c}' with median ({med:.2f})."
          if not is_int
          else f"Replaced {n} outlier values in '{c}' with median ({med})."
      )
  return out, log


def convert_numeric(s):
  cleaned = s.astype(str).str.replace(r"[$,₹€£\s]", "", regex=True)
  num = pd.to_numeric(cleaned, errors="coerce").astype("float64")
  if num.notna().all() and (num % 1 == 0).all():
    return num.astype("int64")
  return num


def convert_dates(s):
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def fill_numeric(df, how="median", cols=None):
  out = df.copy()
  log = []
  cols = cols if cols is not None else get_num_cols(out)
  for c in cols:
    n = int(out[c].isna().sum())
    if n == 0 or out[c].notna().sum() == 0:
      continue
    val = out[c].mean() if how == "mean" else out[c].median()
    if pd.api.types.is_integer_dtype(out[c]):
      val = int(round(val))
    out[c] = out[c].fillna(val)
    log.append(f"Filled {n} nulls in '{c}' with {how} ({_r(val)}).")
  return out, log


def fill_mode(df, cols=None):
  out = df.copy()
  log = []
  cols = cols if cols is not None else get_cat_cols(out)
  for c in cols:
    n = int(out[c].isna().sum())
    mode = out[c].mode(dropna=True)
    if n == 0 or mode.empty:
      continue
    out[c] = out[c].fillna(mode.iloc[0])
    log.append(f"Filled {n} nulls in '{c}' with mode ('{mode.iloc[0]}').")
  return out, log


def fill_all_nulls(df, num_how="median"):
  """Fills nulls in EVERY column: numeric -> mean/median, all others -> mode."""
  out, log = fill_numeric(df, num_how)
  num_set = set(get_num_cols(out))
  rest = [c for c in out.columns if c not in num_set and out[c].isna().any()]
  out, log2 = fill_mode(out, rest)
  return out, log + log2


# ==========================================
# DIAGNOSTICS
# ==========================================
@st.cache_data(show_spinner=False)
def run_data_diagnostics(df, k=1.5):
  total_rows, total_cols = df.shape
  total_nulls = int(df.isnull().sum().sum())
  duplicate_rows = int(df.duplicated().sum())

  audit_rows = []
  for col in df.columns:
    dtype = str(df[col].dtype)
    null_count = int(df[col].isnull().sum())
    null_pct = round((null_count / len(df)) * 100, 2) if len(df) > 0 else 0
    unique_count = int(df[col].nunique(dropna=True))
    status = "✅ Clean"

    if is_text_dtype(df[col]):
      non_null = df[col].dropna().astype(str).str.strip()
      cleaned_num = non_null.str.replace(r"[$,]", "", regex=True)
      numeric_converted = pd.to_numeric(cleaned_num, errors="coerce")

      if len(non_null) > 0 and numeric_converted.notna().mean() > 0.8:
        if (numeric_converted.dropna() % 1 == 0).all():
          status = "⚠️ Integers stored as Object"
        else:
          status = "⚠️ Floats stored as Object"
      elif len(non_null) > 0:
        date_converted = convert_dates(non_null)
        if date_converted.notna().mean() > 0.8:
          status = "📅 Dates stored as Object (Not Date Format)"
    elif "datetime" in dtype:
      status = "✅ Proper Date Format"

    if null_pct > 20 and status == "✅ Clean":
      status = f"⚠️ High Nulls ({null_pct}%)"

    audit_rows.append({
        "Column": col,
        "Current Dtype": dtype,
        "Non-Null Count": len(df) - null_count,
        "Null Count": null_count,
        "Null %": f"{null_pct}%",
        "Unique Values": unique_count,
        "Diagnostic Status": status,
    })

  audit_df = pd.DataFrame(audit_rows)

  # Outlier Detection (IQR Method) + skewness
  total_outliers = 0
  outlier_summary = {}
  outlier_details = []
  skew = {}

  for c in get_num_cols(df):
    q1, q3, iqr, lower_bound, upper_bound = iqr_bounds(df[c], k)
    sk = df[c].skew()
    skew[c] = None if pd.isna(sk) else round(float(sk), 3)
    out_count = int(outlier_mask(df[c], k).sum())

    if out_count > 0:
      outlier_summary[c] = out_count
      total_outliers += out_count
      outlier_details.append({
          "Numeric Column": c,
          "Non-Null Count": int(df[c].notna().sum()),
          "Outlier Count": out_count,
          "Outlier %": round(out_count / max(df[c].notna().sum(), 1) * 100, 2),
          "Lower Bound (Q1 - k*IQR)": round(float(lower_bound), 2),
          "Upper Bound (Q3 + k*IQR)": round(float(upper_bound), 2),
          "Min": round(float(df[c].min()), 2),
          "Max": round(float(df[c].max()), 2),
          "Skewness": skew[c],
      })

  remaining_type_issues = int(
      audit_df["Diagnostic Status"].str.contains("Integers|Floats|Dates").sum()
  )

  return {
      "total_rows": total_rows,
      "total_cols": total_cols,
      "total_nulls": total_nulls,
      "duplicate_rows": duplicate_rows,
      "audit_df": audit_df,
      "total_outliers": total_outliers,
      "outlier_summary": outlier_summary,
      "outlier_details_df": pd.DataFrame(outlier_details),
      "remaining_type_issues": remaining_type_issues,
      "skew": skew,
      "k": k,
  }


def build_dataset_context(df, diag):
  return f"""
Dataset Shape: {diag['total_rows']} rows x {diag['total_cols']} columns
Missing Cells: {diag['total_nulls']} | Duplicate Rows: {diag['duplicate_rows']} | Total IQR Outliers: {diag['total_outliers']}
Outlier Breakdown by Column: {diag['outlier_summary']}
Skewness by Numeric Column: {diag['skew']}

Columns & Audit Status:
{diag['audit_df'].to_string(index=False)}

Descriptive Statistics (df.describe):
{df.describe(include='all').to_string()}

First 5 Sample Rows:
{df.head(5).to_string(index=False)}
"""


@st.cache_data(show_spinner=False)
def to_excel_bytes(df, log_entries=()):
  buf = io.BytesIO()
  try:
    writer = pd.ExcelWriter(buf, engine="openpyxl")
  except ImportError:
    writer = pd.ExcelWriter(buf, engine="xlsxwriter")
  with writer:
    df.to_excel(writer, index=False, sheet_name="Cleaned Data")
    if log_entries:
      pd.DataFrame({
          "Step": range(1, len(log_entries) + 1),
          "Change": list(log_entries),
      }).to_excel(writer, index=False, sheet_name="Cleaning Log")
  return buf.getvalue()


# ==========================================
# GROQ AI AUTO-FIX ENGINE
# ==========================================
AI_ACTIONS = [
    "convert_to_numeric",
    "convert_to_datetime",
    "drop_duplicates",
    "cap_outliers",
    "median_outliers",
    "remove_outliers",
    "impute_mean",
    "impute_median",
    "impute_mode",
    "drop_null_rows",
    "none",
]
AI_PRIORITY = AI_ACTIONS[:-1]  # execution order (types → dupes → outliers → nulls)


def build_ai_profile(df, diag):
  k = diag["k"]
  audit = diag["audit_df"].drop_duplicates("Column").set_index("Column")
  lines = [
      f"Rows: {len(df)} | Columns: {df.shape[1]} | Duplicate rows:"
      f" {diag['duplicate_rows']} | IQR multiplier: {k}"
  ]
  for c in df.columns:
    row = audit.loc[c]
    info = {
        "column": str(c),
        "dtype": row["Current Dtype"],
        "diagnostic_status": row["Diagnostic Status"],
        "null_count": int(row["Null Count"]),
        "null_pct": row["Null %"],
        "unique_values": int(row["Unique Values"]),
    }
    s = df[c]
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
      _, _, _, lo, hi = iqr_bounds(s, k)
      n_out = int(outlier_mask(s, k).sum())
      info.update({
          "skewness": diag["skew"].get(c),
          "min": _r(s.min()),
          "max": _r(s.max()),
          "mean": _r(s.mean()),
          "median": _r(s.median()),
          "outlier_count": n_out,
          "outlier_pct": _r(n_out / max(s.notna().sum(), 1) * 100, 2),
          "lower_bound": _r(lo),
          "upper_bound": _r(hi),
      })
    else:
      info["sample_values"] = s.dropna().astype(str).unique()[:5].tolist()
    lines.append(json.dumps(info, default=str))
  return "\n".join(lines)


def request_ai_plan(client, model, profile, user_notes=""):
  system_prompt = (
      "You are a senior data scientist deciding the best statistical cleaning"
      " strategy per column. Respond with ONLY a JSON object, no markdown:\n"
      '{"summary": "<2-4 sentence overview of strategy>", "actions":'
      ' [{"column": "<exact column name, or __ALL__ for dataset-wide actions>",'
      ' "action": "<one of: ' + ", ".join(AI_ACTIONS) + '>",'
      ' "reason": "<short statistical justification>"}]}\n\n'
      "Guidelines:\n"
      "- convert_to_numeric / convert_to_datetime only for columns whose"
      " diagnostic_status says they are stored as Object.\n"
      "- drop_duplicates (column __ALL__) only if duplicate rows > 0.\n"
      "- Skewed columns (|skewness| > 1) with moderate outliers (< ~5%):"
      " cap_outliers (winsorize). Roughly symmetric columns with few extreme"
      " impossible/erroneous values: remove_outliers. Use median_outliers when"
      " you want to keep the row but distrust the value. Use remove_outliers"
      " sparingly, since it deletes whole rows.\n"
      "- Nulls: impute_median for skewed numeric, impute_mean for symmetric"
      " numeric, impute_mode for categorical. Use drop_null_rows only when a"
      " column has very few nulls and imputing would be misleading.\n"
      "- Do NOT touch ID-like columns, and skip columns that are already clean"
      " (use at most one action per issue). Use exact column names only.\n"
      "- Output a JSON object only."
  )
  user_prompt = f"Dataset diagnostic profile:\n{profile}"
  if user_notes.strip():
    user_prompt += f"\n\nExtra user instructions (follow them): {user_notes.strip()}"
  messages = [
      {"role": "system", "content": system_prompt},
      {"role": "user", "content": user_prompt},
  ]
  try:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
        response_format={"type": "json_object"},
    )
  except Exception:
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0.1
    )
  return parse_json_loose(resp.choices[0].message.content)


def execute_ai_plan(df, plan, k):
  """Validates and runs the AI plan. Returns (new_df, log_lines, report_df)."""
  out = df.copy()
  log, report = [], []
  raw_actions = plan.get("actions", []) if isinstance(plan, dict) else []

  valid = []
  for a in raw_actions:
    if not isinstance(a, dict):
      continue
    col = a.get("column")
    act = str(a.get("action", "")).strip().lower()
    reason = str(a.get("reason", ""))
    if act == "none" or act not in AI_ACTIONS:
      report.append((col, act, reason, "Skipped (no-op / unknown action)"))
      continue
    needs_col = act not in ("drop_duplicates", "drop_null_rows")
    if needs_col and col not in out.columns:
      report.append((col, act, reason, "Skipped (column not found)"))
      continue
    valid.append({"column": col, "action": act, "reason": reason})

  for act in AI_PRIORITY:
    group = [a for a in valid if a["action"] == act]
    if not group:
      continue

    if act == "remove_outliers":
      cols = list(dict.fromkeys(a["column"] for a in group))
      cols = [c for c in cols if pd.api.types.is_numeric_dtype(out[c])]
      new, lg = treat_outliers(out, cols, "remove", k)
      if len(new) == 0:
        lg, new = [], out
        res = "Skipped (would remove every row)"
      else:
        out = new
        res = lg[0] if lg else "No outliers found"
      log += [f"🤖 AI: {x}" for x in lg]
      for a in group:
        report.append((a["column"], act, a["reason"], res))
      continue

    for a in group:
      col, reason = a["column"], a["reason"]
      res, lg = "No change", []
      try:
        if act == "convert_to_numeric":
          if pd.api.types.is_numeric_dtype(out[col]):
            res = "Already numeric"
          else:
            new = convert_numeric(out[col])
            if new.notna().sum() < 0.8 * max(out[col].notna().sum(), 1):
              res = "Skipped (conversion would discard >20% of values)"
            else:
              lost = int(new.isna().sum() - out[col].isna().sum())
              out[col] = new
              res = f"Converted '{col}' to {new.dtype} ({lost} values became null)"
              lg = [res]
        elif act == "convert_to_datetime":
          if pd.api.types.is_datetime64_any_dtype(out[col]):
            res = "Already datetime"
          else:
            new = convert_dates(out[col])
            if new.notna().sum() < 0.8 * max(out[col].notna().sum(), 1):
              res = "Skipped (conversion would discard >20% of values)"
            else:
              lost = int(new.isna().sum() - out[col].isna().sum())
              out[col] = new
              res = f"Converted '{col}' to datetime ({lost} values became null)"
              lg = [res]
        elif act == "drop_duplicates":
          before = len(out)
          out = out.drop_duplicates()
          res = f"Dropped {before - len(out)} duplicate rows"
          lg = [res] if before != len(out) else []
        elif act in ("cap_outliers", "median_outliers"):
          if not pd.api.types.is_numeric_dtype(out[col]):
            res = "Skipped (not numeric)"
          else:
            method = "cap" if act == "cap_outliers" else "median"
            out, lg = treat_outliers(out, [col], method, k)
            res = lg[0] if lg else "No outliers found"
        elif act in ("impute_mean", "impute_median"):
          if not pd.api.types.is_numeric_dtype(out[col]):
            res = "Skipped (not numeric)"
          else:
            out, lg = fill_numeric(
                out, "mean" if act == "impute_mean" else "median", [col]
            )
            res = lg[0] if lg else "No nulls found"
        elif act == "impute_mode":
          out, lg = fill_mode(out, [col])
          res = lg[0] if lg else "No nulls found"
        elif act == "drop_null_rows":
          subset = [col] if col in out.columns else None
          new = out.dropna(subset=subset)
          if len(new) == 0:
            res = "Skipped (would remove every row)"
          else:
            res = f"Dropped {len(out) - len(new)} rows with nulls" + (
                f" in '{col}'" if subset else ""
            )
            lg = [res] if len(out) != len(new) else []
            out = new
      except Exception as e:
        res, lg = f"Failed: {e}", []
      log += [f"🤖 AI: {x}" for x in lg]
      report.append((col, act, reason, res))

  report_df = pd.DataFrame(
      report, columns=["Column", "Action", "AI Reasoning", "Result"]
  )
  return out, log, report_df


# ==========================================
# CHART RENDERER
# ==========================================
def render_plotly_chart(
    data, chart_type, x_col, y_col=None, color_col=None, title=""
):
  """Safely builds Plotly charts without breaking on raw/unaggregated or missing Y columns."""
  chart_type = chart_type.lower().strip()
  num_cols = data.select_dtypes(include="number").columns.tolist()

  if chart_type in ["bar", "line", "scatter", "box"] and (
      not y_col or y_col not in data.columns
  ):
    fallback_nums = [c for c in num_cols if c != x_col]
    y_col = fallback_nums[0] if fallback_nums else None

  y_is_num = bool(
      y_col and y_col in data.columns and pd.api.types.is_numeric_dtype(data[y_col])
  )

  if "pie" in chart_type:
    if y_is_num:
      grouped = data.groupby(x_col, as_index=False)[y_col].sum()
      return px.pie(
          grouped, names=x_col, values=y_col, title=title or f"{y_col} by {x_col}"
      )
    counts = data[x_col].value_counts().reset_index()
    counts.columns = [x_col, "Count"]
    return px.pie(
        counts, names=x_col, values="Count", title=title or f"{x_col} Breakdown"
    )

  elif "bar" in chart_type:
    if y_is_num:
      if not pd.api.types.is_numeric_dtype(data[x_col]):
        group_keys = (
            [x_col, color_col]
            if (color_col and color_col in data.columns and color_col != x_col)
            else [x_col]
        )
        plot_df = data.groupby(group_keys, as_index=False)[y_col].mean()
        return px.bar(
            plot_df,
            x=x_col,
            y=y_col,
            color=color_col if color_col in plot_df.columns else None,
            barmode="group",
            title=title or f"Average {y_col} by {x_col}",
        )
      return px.bar(
          data, x=x_col, y=y_col, color=color_col,
          title=title or f"{y_col} vs {x_col}",
      )
    counts = data[x_col].value_counts().reset_index()
    counts.columns = [x_col, "Count"]
    return px.bar(counts, x=x_col, y="Count", title=title or f"Count of {x_col}")

  elif "line" in chart_type:
    if y_is_num:
      group_keys = (
          [x_col, color_col]
          if (color_col and color_col in data.columns and color_col != x_col)
          else [x_col]
      )
      plot_df = (
          data.groupby(group_keys, as_index=False)[y_col]
          .mean()
          .sort_values(by=x_col)
      )
      return px.line(
          plot_df,
          x=x_col,
          y=y_col,
          color=color_col if color_col in plot_df.columns else None,
          markers=True,
          title=title or f"{y_col} Trend over {x_col}",
      )
    counts = data[x_col].value_counts().sort_index().reset_index()
    counts.columns = [x_col, "Count"]
    return px.line(
        counts, x=x_col, y="Count", markers=True, title=title or f"{x_col} Trend"
    )

  elif "scatter" in chart_type:
    if y_col and y_col in data.columns:
      return px.scatter(
          data, x=x_col, y=y_col, color=color_col,
          title=title or f"{y_col} vs {x_col}",
      )
    return px.histogram(
        data, x=x_col, color=color_col, title=title or f"Distribution of {x_col}"
    )

  elif "box" in chart_type:
    return px.box(
        data,
        x=x_col,
        y=y_col if (y_col and y_col in data.columns) else None,
        color=color_col,
        title=title or f"Box Plot of {y_col or x_col}",
    )

  else:  # Histogram default
    return px.histogram(
        data, x=x_col, color=color_col, title=title or f"Distribution of {x_col}"
    )


# ==========================================
# SIDEBAR NAVIGATION & GROQ CONFIG
# ==========================================
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio(
    "Go to:",
    [
        "🏠 Overview & Outlier Check",
        "🛠️ Data Cleaning & Quick-Fix",
        "📈 Interactive Chart Builder",
        "🤖 Groq AI Data Analyst",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("🚨 Outlier Sensitivity")
iqr_k = st.sidebar.slider(
    "IQR multiplier (k)",
    min_value=1.0,
    max_value=3.0,
    value=1.5,
    step=0.5,
    help=(
        "Outliers lie outside [Q1 - k·IQR, Q3 + k·IQR]. 1.5 is the standard"
        " rule; 3.0 flags only extreme outliers. Applies to every page."
    ),
)

st.sidebar.markdown("---")
st.sidebar.subheader("🔑 Groq AI Settings")
default_key = os.environ.get("GROQ_API_KEY", "")
if not default_key:
  try:
    default_key = st.secrets.get("GROQ_API_KEY", "")
  except Exception:
    default_key = ""

groq_api_key = st.sidebar.text_input(
    "Enter Groq API Key:",
    value=default_key,
    type="password",
    placeholder="gsk_...",
)

groq_model = st.sidebar.selectbox(
    "Select Active Groq Model:",
    [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "qwen/qwen3-32b",
    ],
    index=0,
    help=(
        "openai/gpt-oss-120b is Groq's official replacement for"
        " llama-3.3-70b-versatile and supports Structured Outputs & Tool"
        " Calling."
    ),
)

st.sidebar.markdown("---")
if st.session_state["df"] is not None:
  st.sidebar.success(
      f"Active Dataset: **{st.session_state['df'].shape[0]} rows** ×"
      f" **{st.session_state['df'].shape[1]} cols**"
  )
else:
  st.sidebar.info("No dataset loaded yet.")

# --- Main App Banner ---
st.markdown(
    """
    <div style="text-align: center;">
        <h1>✨ Automated Data Analyzer & Visualization System ✨</h1>
        <p style='font-size:18px; color:#f0f0f0;'>
            Upload your dataset, explore insights, and generate beautiful graphs effortlessly 🚀
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")

if st.session_state["flash"]:
  st.success(st.session_state["flash"])
  st.session_state["flash"] = None


# ==========================================
# PAGE 1: UPLOAD, DESCRIBE, HEALTH AUDIT & OUTLIERS
# ==========================================
if page == "🏠 Overview & Outlier Check":
  st.title("📊 Data Upload, Summary & Outlier Overview")

  col_up1, col_up2 = st.columns(2)
  with col_up1:
    uploaded_file = st.file_uploader(
        "📂 Upload your CSV or Excel file", type=["csv", "xlsx"]
    )
  with col_up2:
    example_dataset = st.selectbox(
        "Or load an example dataset:",
        ["None", "Iris", "Tips", "Titanic"],
        key="example_data_selector",
    )

  # Load only when the source actually changes, so cleaned data is never overwritten.
  if uploaded_file is not None:
    sig = f"upload::{uploaded_file.name}::{uploaded_file.size}"
    if st.session_state["source_sig"] != sig:
      try:
        set_new_dataset(load_data(uploaded_file), sig)
        st.success("🎉 Data uploaded successfully!")
      except Exception as e:
        st.error(f"❌ Error loading uploaded file: {e}")
  elif example_dataset != "None":
    sig = f"example::{example_dataset}"
    if st.session_state["source_sig"] != sig:
      with st.spinner(f"Loading {example_dataset} dataset..."):
        try:
          set_new_dataset(
              normalize_df(sns.load_dataset(example_dataset.lower())), sig
          )
          st.success(f"🎉 {example_dataset} dataset loaded successfully!")
        except Exception as e:
          st.error(f"❌ Error loading example dataset: {e}")
  else:
    st.session_state["source_sig"] = None

  if st.session_state["df"] is not None:
    df = st.session_state["df"]
    diag = run_data_diagnostics(df, iqr_k)

    st.markdown("---")
    st.subheader("📌 Quick Dataset KPIs")
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("Total Rows", f"{diag['total_rows']:,}")
    kpi2.metric("Total Columns", diag["total_cols"])
    kpi3.metric("Missing Cells", f"{diag['total_nulls']:,}")
    kpi4.metric("Duplicate Rows", f"{diag['duplicate_rows']:,}")
    kpi5.metric("Total Outliers", f"{diag['total_outliers']:,}")

    st.subheader("🔍 Preview of Loaded Data")
    show_df(df.head())

    st.subheader("📑 Descriptive Statistics (`describe`)")
    show_df(df.describe(include="all").astype(str))

    # ---------- Outlier detection & inspection ----------
    st.subheader(f"🚨 Outlier Detection & Inspection (IQR × {iqr_k})")
    num_cols = get_num_cols(df)

    if diag["total_outliers"] > 0:
      st.warning(
          f"⚠️ Detected **{diag['total_outliers']} outliers** across"
          f" **{len(diag['outlier_summary'])}** numeric columns. Inspect them"
          " below, then go to **🛠️ Data Cleaning & Quick-Fix** to treat them."
      )
      show_df(diag["outlier_details_df"])
    else:
      st.success("✅ No statistical outliers detected in any numeric columns!")

    if num_cols:
      insp_tab1, insp_tab2 = st.tabs([
          "📦 Box Plot Inspector (Single Column)",
          "🧮 All-Column Box Plot Overview",
      ])

      with insp_tab1:
        default_idx = 0
        for i, c in enumerate(num_cols):
          if c in diag["outlier_summary"]:
            default_idx = i
            break
        sel = st.selectbox(
            "Numeric column to inspect:",
            num_cols,
            index=default_idx,
            key="inspect_col",
        )
        series = df[sel]

        if series.notna().sum() == 0:
          st.info("This column has no non-null values.")
        else:
          q1, q3, iqr, lo, hi = iqr_bounds(series, iqr_k)
          mask = outlier_mask(series, iqr_k)

          r1 = st.columns(4)
          r1[0].metric("Non-Null Count", f"{int(series.notna().sum()):,}")
          r1[1].metric("Q1 (25%)", f"{q1:,.2f}")
          r1[2].metric("Q3 (75%)", f"{q3:,.2f}")
          r1[3].metric("IQR", f"{iqr:,.2f}")
          r2 = st.columns(3)
          r2[0].metric("Lower Bound", f"{lo:,.2f}")
          r2[1].metric("Upper Bound", f"{hi:,.2f}")
          r2[2].metric("Outliers Found", f"{int(mask.sum()):,}")

          plot_df = pd.DataFrame({sel: series.astype("float64")})
          pts = "all" if len(plot_df) <= 5000 else "outliers"

          pc1, pc2 = st.columns(2)
          with pc1:
            fig_box = px.box(
                plot_df, y=sel, points=pts, title=f"Box Plot — {sel}"
            )
            fig_box.add_hline(
                y=lo, line_dash="dash", line_color="#ff6f61",
                annotation_text=f"Lower {lo:,.2f}",
            )
            fig_box.add_hline(
                y=hi, line_dash="dash", line_color="#ff6f61",
                annotation_text=f"Upper {hi:,.2f}",
            )
            show_plot(fig_box)
          with pc2:
            fig_hist = px.histogram(
                plot_df, x=sel, nbins=40, title=f"Distribution — {sel}"
            )
            fig_hist.add_vline(x=lo, line_dash="dash", line_color="#ff6f61")
            fig_hist.add_vline(x=hi, line_dash="dash", line_color="#ff6f61")
            show_plot(fig_hist)

          st.markdown(f"**📋 Outlier rows in `{sel}`**")
          if mask.any():
            out_rows = df[mask].copy()
            below = (out_rows[sel] < lo).to_numpy(dtype=bool)
            out_rows.insert(
                0,
                "Outlier Side",
                np.where(below, "⬇️ Below lower bound", "⬆️ Above upper bound"),
            )
            out_rows = out_rows.sort_values(by=sel, ascending=False)
            if len(out_rows) > 1000:
              st.caption(f"Showing first 1,000 of {len(out_rows):,} outlier rows.")
            show_df(out_rows.head(1000))
            st.download_button(
                "📥 Download these outlier rows (CSV)",
                data=out_rows.to_csv(index=False).encode("utf-8"),
                file_name=f"outliers_{sel}.csv",
                mime="text/csv",
                key=f"dl_outliers_{sel}",
            )
          else:
            st.success(
                f"✅ No outliers in `{sel}` within [{lo:,.2f}, {hi:,.2f}]."
            )

      with insp_tab2:
        cols_sel = st.multiselect(
            "Columns to compare (each plot has its own Y-axis):",
            num_cols,
            default=num_cols[:6],
            key="overview_box_cols",
        )
        if cols_sel:
          long_df = df[cols_sel].astype("float64").melt(
              var_name="Column", value_name="Value"
          )
          fig_all = px.box(
              long_df,
              y="Value",
              facet_col="Column",
              facet_col_wrap=3,
              points="outliers",
              color="Column",
          )
          fig_all.update_yaxes(matches=None, showticklabels=True)
          fig_all.for_each_annotation(
              lambda a: a.update(text=a.text.split("=")[-1])
          )
          fig_all.update_layout(
              showlegend=False, height=320 * int(np.ceil(len(cols_sel) / 3))
          )
          show_plot(fig_all)
    else:
      st.info("No numeric columns available for outlier inspection.")

    # ---------- Health audit ----------
    st.subheader("🩺 Column-by-Column Data Health & Type Audit")
    st.caption(
        "Includes non-null counts, null counts, unique values and data-type"
        " mismatch diagnostics."
    )
    show_df(diag["audit_df"])

    with st.expander(f"♊ Duplicate Row Check ({diag['duplicate_rows']:,} duplicates)"):
      if diag["duplicate_rows"] > 0:
        dupes = df[df.duplicated(keep=False)].sort_values(by=list(df.columns))
        st.caption(
            f"{len(dupes):,} rows are involved in duplication (showing up to 500)."
        )
        show_df(dupes.head(500))
      else:
        st.success("✅ No duplicate rows found.")
  else:
    st.warning(
        "⚠ Please upload a dataset or select an example dataset above to get"
        " started."
    )


# ==========================================
# PAGE 2: DATA CLEANING & QUICK-FIX TOOLKIT
# ==========================================
elif page == "🛠️ Data Cleaning & Quick-Fix":
  st.title("🛠️ Analyst Quick-Fix & Data Cleaning Toolkit")

  if st.session_state["df"] is None:
    st.warning(
        "⚠ No dataset found. Please return to **🏠 Overview & Outlier Check**"
        " in the sidebar to upload or select a dataset first."
    )
  else:
    df = st.session_state["df"]
    diag = run_data_diagnostics(df, iqr_k)
    audit_df = diag["audit_df"]

    # --- Undo / Restore bar ---
    ub1, ub2, ub3 = st.columns([1, 1, 3])
    with ub1:
      if st.button(
          "↩️ Undo Last Change", disabled=st.session_state["df_backup"] is None
      ):
        st.session_state["df"] = st.session_state["df_backup"]
        st.session_state["df_backup"] = None
        st.session_state["cleaning_log"].append(
            f"[{datetime.now():%H:%M:%S}] Undid the last change."
        )
        flash("↩️ Last change undone.")
        st.rerun()
    with ub2:
      if st.button(
          "♻️ Restore Original", disabled=st.session_state["df_original"] is None
      ):
        st.session_state["df_backup"] = st.session_state["df"].copy()
        st.session_state["df"] = st.session_state["df_original"].copy()
        st.session_state["cleaning_log"].append(
            f"[{datetime.now():%H:%M:%S}] Restored the original dataset."
        )
        flash("♻️ Original dataset restored.")
        st.rerun()
    with ub3:
      st.caption(
          f"Current dataset: **{df.shape[0]:,} rows × {df.shape[1]} cols** |"
          f" Nulls: **{diag['total_nulls']:,}** | Duplicates:"
          f" **{diag['duplicate_rows']:,}** | Outliers (k={iqr_k}):"
          f" **{diag['total_outliers']:,}**"
      )

    tool_tab1, tool_tab2, tool_tab3, tool_tab4, tool_tab5 = st.tabs([
        "🔄 Auto-Fix Data Types",
        "🧹 Handle Nulls & Duplicates",
        "🚨 Outlier Treatment",
        "✨ Auto-Fix with Groq AI",
        "📊 Correlation Matrix",
    ])

    # ---------- TAB 1: DATA TYPES ----------
    with tool_tab1:
      st.write(
          "Convert misformatted `object` columns into proper integers, floats,"
          " or datetime objects."
      )
      fixable_cols = audit_df[
          audit_df["Diagnostic Status"].str.contains("Integers|Floats|Dates")
      ]["Column"].tolist()
      if fixable_cols:
        selected_fix_cols = st.multiselect(
            "Select columns to auto-convert:",
            options=fixable_cols,
            default=fixable_cols,
        )
        if st.button("Apply Type Conversions") and selected_fix_cols:
          df_fixed = df.copy()
          status_map = audit_df.drop_duplicates("Column").set_index("Column")[
              "Diagnostic Status"
          ]
          log = []
          for c in selected_fix_cols:
            if c not in df_fixed.columns:
              continue
            if "Dates" in status_map[c]:
              new = convert_dates(df_fixed[c])
              kind = "datetime"
            else:
              new = convert_numeric(df_fixed[c])
              kind = "integer" if pd.api.types.is_integer_dtype(new) else "float"
            lost = int(new.isna().sum() - df_fixed[c].isna().sum())
            df_fixed[c] = new
            log.append(
                f"Converted '{c}' to {kind} ({lost} unparseable values became null)."
            )
          commit(df_fixed, log)
          flash("✅ Data types updated! " + " ".join(log))
          st.rerun()
      else:
        st.info("🎉 All columns appear to be in their proper data types.")

    # ---------- TAB 2: NULLS & DUPLICATES ----------
    with tool_tab2:
      c1, c2 = st.columns(2)
      with c1:
        st.write(f"**Duplicate Rows Found:** {diag['duplicate_rows']}")
        if st.button("Drop Duplicate Rows", disabled=diag["duplicate_rows"] == 0):
          new = df.drop_duplicates()
          commit(new, [f"Dropped {len(df) - len(new)} duplicate rows."])
          flash(f"Removed {len(df) - len(new)} duplicate rows.")
          st.rerun()

        null_view = audit_df[audit_df["Null Count"] > 0][
            ["Column", "Non-Null Count", "Null Count", "Null %"]
        ]
        if not null_view.empty:
          st.write("**Columns with missing values:**")
          show_df(null_view)

      with c2:
        null_action = st.selectbox(
            "Missing Value Strategy:",
            [
                "None",
                "Fill ALL nulls (numeric → Median, everything else → Mode)",
                "Fill ALL nulls (numeric → Mean, everything else → Mode)",
                "Drop rows with any nulls",
                "Fill numeric nulls with Mean",
                "Fill numeric nulls with Median",
                "Fill categorical nulls with Mode",
            ],
        )
        st.caption(
            "💡 Numeric-only or categorical-only strategies leave nulls in the"
            " other column types. Use **Fill ALL nulls** to clear everything."
        )
        if st.button("Apply Null Fix"):
          if null_action == "None":
            st.warning("Pick a Missing Value Strategy first.")
          else:
            nulls_before = int(df.isna().sum().sum())
            df_clean, log = df.copy(), []
            if null_action == "Drop rows with any nulls":
              df_clean = df_clean.dropna()
              log = [f"Dropped {len(df) - len(df_clean)} rows containing nulls."]
            elif "Mean, everything" in null_action or "Mean, " in null_action:
              df_clean, log = fill_all_nulls(df_clean, "mean")
            elif null_action.startswith("Fill ALL"):
              df_clean, log = fill_all_nulls(df_clean, "median")
            elif null_action == "Fill numeric nulls with Mean":
              df_clean, log = fill_numeric(df_clean, "mean")
            elif null_action == "Fill numeric nulls with Median":
              df_clean, log = fill_numeric(df_clean, "median")
            elif null_action == "Fill categorical nulls with Mode":
              df_clean, log = fill_mode(df_clean)

            nulls_after = int(df_clean.isna().sum().sum())
            left_cols = [c for c in df_clean.columns if df_clean[c].isna().any()]

            if len(df_clean) == 0:
              st.error("❌ That would remove every row — action cancelled.")
            elif nulls_after == nulls_before and len(df_clean) == len(df):
              st.warning(
                  "⚠️ Nothing changed — this strategy doesn't apply to the"
                  " columns that contain nulls"
                  + (f" ({', '.join(map(str, left_cols))})" if left_cols else "")
                  + ". Try **Fill ALL nulls**."
              )
            else:
              commit(df_clean, log)
              msg = f"✅ Nulls: {nulls_before:,} → {nulls_after:,}."
              if nulls_after:
                msg += (
                    " Still has nulls in: "
                    + ", ".join(map(str, left_cols))
                    + " — apply another strategy to clear them."
                )
              flash(msg)
              st.rerun()

    # ---------- TAB 3: MANUAL OUTLIER TREATMENT ----------
    with tool_tab3:
      cols_with_out = list(diag["outlier_summary"].keys())
      if cols_with_out:
        show_df(diag["outlier_details_df"])

        method_label = st.radio(
            "Treatment method:",
            [
                "🗑️ Remove Outliers (IQR)",
                "🧢 Cap / Winsorize (clip to Lower/Upper IQR bounds)",
                "🎯 Replace Outliers with Median",
            ],
        )
        method = (
            "remove"
            if method_label.startswith("🗑️")
            else "cap" if method_label.startswith("🧢") else "median"
        )
        scope = st.radio(
            "Apply to:",
            ["Single column", "All columns with outliers"],
            horizontal=True,
        )
        if scope == "Single column":
          target_cols = [
              st.selectbox("Select column with outliers:", cols_with_out)
          ]
        else:
          target_cols = cols_with_out

        n_affected = sum(diag["outlier_summary"][c] for c in target_cols)
        st.caption(
            f"Will treat **{n_affected}** outlier values in"
            f" **{len(target_cols)}** column(s) using IQR × {iqr_k}. Treating"
            " a column can shift its quartiles, so re-check afterwards."
        )

        if st.button(f"Apply: {method_label}"):
          new_df, log = treat_outliers(df, target_cols, method, iqr_k)
          if len(new_df) == 0:
            st.error("❌ That would remove every row — action cancelled.")
          else:
            commit(new_df, log or ["No outliers needed treatment."])
            flash("✅ Outlier treatment applied! " + " ".join(log))
            st.rerun()
      else:
        st.success("🎉 No outliers remaining in the dataset!")

    # ---------- TAB 4: GROQ AI AUTO-FIX ----------
    with tool_tab4:
      st.subheader("✨ Auto-Fix Outliers & Data Issues with Groq AI")
      st.write(
          "Groq reviews the dataset's diagnostics (skewness, outlier counts,"
          " nulls, dtypes) and picks the best statistical strategy per column."
          " Every change is executed automatically and logged. You can undo it"
          " with **↩️ Undo Last Change**."
      )
      if not groq_api_key:
        st.warning("🔑 Enter your **Groq API Key** in the sidebar to use this feature.")
      else:
        ai_notes = st.text_input(
            "Optional instructions for the AI:",
            placeholder="e.g., Keep outliers in 'income'; never drop rows.",
            key="ai_fix_notes",
        )
        run_ai_fix = st.button("✨ Auto-Fix Outliers & Data Issues with Groq AI")
        ai_done = False
        if run_ai_fix:
          with st.spinner(f"{groq_model} is analysing and fixing your data..."):
            try:
              client = Groq(api_key=groq_api_key)
              profile = build_ai_profile(df, diag)
              plan = request_ai_plan(client, groq_model, profile, ai_notes)
              new_df, log, report_df = execute_ai_plan(df, plan, iqr_k)
              commit(new_df, log or ["🤖 AI: no changes were necessary."])
              st.session_state["ai_fix_report"] = {
                  "summary": plan.get("summary", "") if isinstance(plan, dict) else "",
                  "report": report_df,
                  "model": groq_model,
                  "before": df.shape,
                  "after": new_df.shape,
              }
              flash(
                  f"✅ Groq AI applied {len(log)} change(s):"
                  f" {df.shape[0]:,}×{df.shape[1]} → {new_df.shape[0]:,}×{new_df.shape[1]}."
              )
              ai_done = True
            except Exception as e:
              st.error(f"Groq AI Auto-Fix Error: {e}")
        if ai_done:
          st.rerun()

      rep = st.session_state["ai_fix_report"]
      if rep:
        st.markdown(f"**Last AI run** (model: `{rep['model']}`)")
        st.info(rep["summary"] or "No summary returned.")
        st.caption(
            f"Shape: {rep['before'][0]:,}×{rep['before'][1]} →"
            f" {rep['after'][0]:,}×{rep['after'][1]}"
        )
        show_df(rep["report"])

    # ---------- TAB 5: CORRELATION ----------
    with tool_tab5:
      num_df = df.select_dtypes(include="number")
      if num_df.shape[1] >= 2:
        corr = num_df.corr().round(2)
        st.write("**Numeric Correlation Matrix:**")
        show_df(corr)
        show_plot(
            px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation Heatmap",
            )
        )
      else:
        st.info("Need at least 2 numeric columns to compute correlations.")

    # ---------- CLEANING LOG ----------
    log_entries = st.session_state["cleaning_log"]
    with st.expander(f"📜 Cleaning Log ({len(log_entries)} entries)", expanded=bool(log_entries)):
      if log_entries:
        for i, entry in enumerate(log_entries, 1):
          st.write(f"{i}. {entry}")
      else:
        st.caption("No changes made yet.")

    # ---------- EXPORT ----------
    st.markdown("---")
    st.subheader("📥 Export Cleaned Dataset")
    current_df = st.session_state["df"]
    st.caption(
        f"Exporting the current dataset: **{current_df.shape[0]:,} rows ×"
        f" {current_df.shape[1]} columns**. The Excel file also includes a"
        " 'Cleaning Log' sheet."
    )
    if not log_entries:
      st.warning(
          "⚠️ No cleaning has been applied yet, so this export is identical to"
          " the original data. Click an **Apply** button in a tab above first."
      )
    orig_df = st.session_state["df_original"]
    if orig_df is not None:
      d_orig = run_data_diagnostics(orig_df, iqr_k)
      d_now = run_data_diagnostics(current_df, iqr_k)
      show_df(pd.DataFrame({
          "Metric": ["Rows", "Missing Cells", "Duplicate Rows",
                     f"Outliers (IQR×{iqr_k})", "Type Issues"],
          "Original": [d_orig["total_rows"], d_orig["total_nulls"],
                       d_orig["duplicate_rows"], d_orig["total_outliers"],
                       d_orig["remaining_type_issues"]],
          "Exported (Current)": [d_now["total_rows"], d_now["total_nulls"],
                                 d_now["duplicate_rows"], d_now["total_outliers"],
                                 d_now["remaining_type_issues"]],
      }))
    export_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ex1, ex2 = st.columns(2)
    with ex1:
      st.download_button(
          label="📥 Download Cleaned Dataset (CSV)",
          data=current_df.to_csv(index=False).encode("utf-8"),
          file_name=f"cleaned_dataset_{export_stamp}.csv",
          mime="text/csv",
          key="dl_csv",
      )
    with ex2:
      try:
        xlsx_bytes = to_excel_bytes(current_df, tuple(log_entries))
        st.download_button(
            label="📥 Download Cleaned Dataset (Excel .xlsx)",
            data=xlsx_bytes,
            file_name=f"cleaned_dataset_{export_stamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_xlsx",
        )
      except Exception as e:
        st.error(
            f"Excel export unavailable: {e}. Install `openpyxl` or `xlsxwriter`."
        )


# ==========================================
# PAGE 3: INTERACTIVE CHART BUILDER
# ==========================================
elif page == "📈 Interactive Chart Builder":
  st.title("📈 Clean Dataset Visualizer & Chart Builder")

  if st.session_state["df"] is None:
    st.warning(
        "⚠ No dataset found. Please return to **🏠 Overview & Outlier Check**"
        " in the sidebar to upload or select a dataset first."
    )
  else:
    df = st.session_state["df"]
    diag = run_data_diagnostics(df, iqr_k)

    is_clean = (
        diag["total_nulls"] == 0
        and diag["total_outliers"] == 0
        and diag["remaining_type_issues"] == 0
    )
    if is_clean:
      st.success(
          "🎉 Dataset is 100% clean! No null values, no outliers, and all data"
          " types are valid."
      )
      unlocked = True
    else:
      st.info(
          "ℹ️ Clean all issues in **🛠️ Data Cleaning & Quick-Fix** to unlock"
          f" the Chart Builder — Remaining: **{diag['total_nulls']} nulls**,"
          f" **{diag['total_outliers']} outliers**,"
          f" **{diag['remaining_type_issues']} type mismatches**."
      )
      unlocked = st.checkbox(
          "Proceed to the Chart Builder anyway (data not fully clean)",
          key="chart_override",
      )

    if unlocked:
      st.subheader("What graph, chart, or table would you like to generate?")
      chart_choice = st.selectbox(
          "Select visualization type:",
          [
              "Bar Chart",
              "Pie Chart",
              "Line Chart",
              "Scatter Plot",
              "Histogram",
              "Box Plot",
              "Filtered Rows & Columns Table",
          ],
      )

      col_sel1, col_sel2 = st.columns(2)
      with col_sel1:
        chosen_cols = st.multiselect(
            "Type or select column names:",
            options=df.columns.tolist(),
            default=df.columns.tolist()[:2]
            if len(df.columns) >= 2
            else df.columns.tolist(),
        )
      with col_sel2:
        max_r = max(0, len(df) - 1)
        start_r = st.number_input(
            "Start Row:", min_value=0, max_value=max_r, value=0
        )
        end_r = st.number_input(
            "End Row:", min_value=1, max_value=max(len(df), 1), value=max(len(df), 1)
        )

      if chosen_cols and start_r < end_r:
        sub_df = df[chosen_cols].iloc[start_r:end_r]

        if chart_choice == "Filtered Rows & Columns Table":
          show_df(sub_df)
        else:
          c_opt1, c_opt2, c_opt3 = st.columns(3)
          with c_opt1:
            x_c = st.selectbox("Primary / X-Axis Column:", chosen_cols)
          with c_opt2:
            y_options = ["None (Auto / Count)"] + [
                c for c in chosen_cols if c != x_c
            ]
            y_sel = st.selectbox("Value / Y-Axis Column:", y_options)
            y_c = None if y_sel == "None (Auto / Count)" else y_sel
          with c_opt3:
            color_options = ["None"] + [c for c in chosen_cols if c != x_c]
            color_sel = st.selectbox(
                "Group / Color By (Optional):", color_options
            )
            color_c = None if color_sel == "None" else color_sel

          chart_map = {
              "Bar Chart": "bar",
              "Pie Chart": "pie",
              "Line Chart": "line",
              "Scatter Plot": "scatter",
              "Histogram": "histogram",
              "Box Plot": "box",
          }

          try:
            fig = render_plotly_chart(
                sub_df,
                chart_type=chart_map[chart_choice],
                x_col=x_c,
                y_col=y_c,
                color_col=color_c,
            )
            show_plot(fig)
          except Exception as e:
            st.error(f"Could not render {chart_choice}: {e}")


# ==========================================
# PAGE 4: GROQ AI DATA ANALYST
# ==========================================
elif page == "🤖 Groq AI Data Analyst":
  st.title("🤖 Groq AI Data Analyst")

  if st.session_state["df"] is None:
    st.warning(
        "⚠ No dataset found. Please go to **🏠 Overview & Outlier Check** in"
        " the sidebar to upload or select a dataset first."
    )
  elif not groq_api_key:
    st.warning(
        "🔑 Please enter your **Groq API Key** in the left sidebar to unlock"
        " AI summarization, natural-language charts, smart cleaning, and data"
        " Q&A."
    )
  else:
    client = Groq(api_key=groq_api_key)
    df = st.session_state["df"]
    diag = run_data_diagnostics(df, iqr_k)
    dataset_context = build_dataset_context(df, diag)

    ai_tab1, ai_tab2, ai_tab3, ai_tab4 = st.tabs([
        "📝 Auto-Summarize Data",
        "💬 Ask Questions (Data Q&A)",
        "📊 AI Auto-Chart Builder (Structured Output)",
        "🛠️ AI Smart Cleaning Advisor (Tool Calling)",
    ])

    # ------------------------------------------
    # TAB 1: AUTO-SUMMARIZATION OF DATA
    # ------------------------------------------
    with ai_tab1:
      st.subheader("📝 Automated Executive Summary")
      st.write(
          "Generate an instant summary of your dataset's structure, key"
          " statistical patterns, missing data, and outliers."
      )

      if st.button("✨ Generate Dataset Summary"):
        with st.spinner(f"Analyzing dataset with {groq_model}..."):
          try:
            resp = client.chat.completions.create(
                model=groq_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a senior data analyst. Provide a clear,"
                            " well-structured executive summary of the uploaded"
                            " dataset covering: 1) Dataset Overview & Purpose,"
                            " 2) Key Statistical Highlights & Distributions, 3)"
                            " Data Quality, Missing Values & Outlier Risks, and"
                            " 4) Recommended Next Steps."
                        ),
                    },
                    {
                        "role": "user",
                        "content": "Summarize this dataset:\n" + dataset_context,
                    },
                ],
                temperature=0.3,
            )
            st.session_state["ai_summary"] = clean_llm_text(
                resp.choices[0].message.content
            )
          except Exception as e:
            st.error(f"Groq API Error: {e}")

      if st.session_state["ai_summary"]:
        st.markdown(st.session_state["ai_summary"])

    # ------------------------------------------
    # TAB 2: DATA Q&A CHATBOT
    # ------------------------------------------
    with ai_tab2:
      st.subheader("💬 Chat & Ask Questions About Your Dataset")
      st.write(
          "Ask anything about columns, averages, correlations, outliers, or"
          " insights in your uploaded dataset."
      )

      for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
          st.markdown(msg["content"])

      user_question = st.chat_input(
          "Ask a question about your uploaded dataset..."
      )
      if user_question:
        st.session_state["chat_history"].append(
            {"role": "user", "content": user_question}
        )
        with st.chat_message("user"):
          st.markdown(user_question)

        with st.chat_message("assistant"):
          with st.spinner("Thinking..."):
            try:
              messages_payload = [
                  {
                      "role": "system",
                      "content": (
                          "You are a helpful data analyst assistant. Answer"
                          " questions accurately based ONLY on the provided"
                          " dataset context and statistics. If an exact row-level"
                          " calculation is needed that isn't in the summary,"
                          " explain what the summary shows and provide the exact"
                          " Python/Pandas code snippet to compute it.\n\n"
                          f"{dataset_context}"
                      ),
                  }
              ] + st.session_state["chat_history"][-12:]

              chat_resp = client.chat.completions.create(
                  model=groq_model,
                  messages=messages_payload,
                  temperature=0.2,
              )
              answer = clean_llm_text(chat_resp.choices[0].message.content)
              st.markdown(answer)
              st.session_state["chat_history"].append(
                  {"role": "assistant", "content": answer}
              )
            except Exception as e:
              st.error(f"Groq API Error: {e}")

      if st.session_state["chat_history"] and st.button("🗑️ Clear Chat"):
        st.session_state["chat_history"] = []
        st.rerun()

    # ------------------------------------------
    # TAB 3: AI AUTO-CHART (STRUCTURED OUTPUTS)
    # ------------------------------------------
    with ai_tab3:
      st.subheader("📊 AI-Powered Auto-Chart Generator (Structured Outputs)")
      st.write(
          "Describe any chart in plain English (Bar, Line, Scatter, Histogram,"
          " Box, or Pie)."
      )

      chart_prompt = st.text_input(
          "Describe your visualization:",
          placeholder="e.g., Bar chart comparing average tip across days",
      )

      if st.button("🎨 Generate AI Chart") and chart_prompt:
        with st.spinner(
            f"Designing chart via {groq_model} Structured Outputs..."
        ):
          try:
            chart_schema = {
                "type": "object",
                "properties": {
                    "insight_explanation": {
                        "type": "string",
                        "description": (
                            "Brief explanation of why this chart fits the"
                            " request and what to look for."
                        ),
                    },
                    "chart_type": {
                        "type": "string",
                        "enum": [
                            "bar",
                            "line",
                            "scatter",
                            "histogram",
                            "box",
                            "pie",
                        ],
                    },
                    "x_col": {
                        "type": "string",
                        "description": (
                            "Exact column name from the dataset for the X-axis"
                            " or categories."
                        ),
                    },
                    "y_col": {
                        "type": "string",
                        "description": (
                            "Exact numeric column name for the Y-axis, or empty"
                            " string if not applicable."
                        ),
                    },
                    "color_col": {
                        "type": "string",
                        "description": (
                            "Optional categorical column name for color"
                            " grouping, or empty string."
                        ),
                    },
                    "title": {"type": "string"},
                },
                "required": [
                    "insight_explanation",
                    "chart_type",
                    "x_col",
                    "y_col",
                    "color_col",
                    "title",
                ],
                "additionalProperties": False,
            }

            chart_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a visualization expert. Map the user's"
                        " request to exact column names from this dataset."
                        f" Available columns: {list(df.columns)}.\n"
                        f"{dataset_context}"
                    ),
                },
                {"role": "user", "content": chart_prompt},
            ]
            try:
              completion = client.chat.completions.create(
                  model=groq_model,
                  messages=chart_messages,
                  response_format={
                      "type": "json_schema",
                      "json_schema": {
                          "name": "plotly_chart_config",
                          "strict": True,
                          "schema": chart_schema,
                      },
                  },
              )
            except Exception:
              # Fallback for models without strict json_schema support
              fb_messages = [
                  {
                      "role": "system",
                      "content": chart_messages[0]["content"]
                      + "\nRespond with ONLY a JSON object matching this"
                      " schema: "
                      + json.dumps(chart_schema),
                  },
                  chart_messages[1],
              ]
              completion = client.chat.completions.create(
                  model=groq_model,
                  messages=fb_messages,
                  response_format={"type": "json_object"},
              )

            spec = parse_json_loose(completion.choices[0].message.content)
            st.info(spec.get("insight_explanation", ""))

            x_c = spec.get("x_col") if spec.get("x_col") in df.columns else None
            y_c = spec.get("y_col") if spec.get("y_col") in df.columns else None
            c_c = (
                spec.get("color_col")
                if spec.get("color_col") in df.columns
                else None
            )

            if not x_c:
              st.error(
                  "AI could not match a valid column from your dataset. Try"
                  " naming a column directly."
              )
            else:
              fig = render_plotly_chart(
                  df,
                  chart_type=spec.get("chart_type", "histogram"),
                  x_col=x_c,
                  y_col=y_c,
                  color_col=c_c,
                  title=spec.get("title", ""),
              )
              show_plot(fig)
          except Exception as e:
            st.error(f"Chart Generation Error: {e}")

    # ------------------------------------------
    # TAB 4: SMART CLEANING ADVISOR (TOOL CALLING)
    # ------------------------------------------
    with ai_tab4:
      st.subheader("🛠️ Smart AI Cleaning Advisor & Auto-Pipeline (Tool Calling)")
      st.write(
          "Ask Groq to inspect your dataset health and automatically run"
          " cleaning actions."
      )

      clean_instruction = st.text_input(
          "Tell the AI how to clean or inspect your dataset:",
          value=(
              "Inspect the dataset issues and execute the safest cleaning"
              " steps."
          ),
      )

      if st.button("🤖 Run AI Cleaning Agent"):
        with st.spinner(f"Running {groq_model} Tool-Calling Agent..."):
          try:
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "drop_duplicate_rows",
                        "description": (
                            "Removes exact duplicate rows from the active"
                            " dataset."
                        ),
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "impute_missing_values",
                        "description": (
                            "Fills missing values across numeric and"
                            " categorical columns."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "numeric_strategy": {
                                    "type": "string",
                                    "enum": ["mean", "median", "drop"],
                                },
                                "categorical_strategy": {
                                    "type": "string",
                                    "enum": ["mode", "drop"],
                                },
                            },
                            "required": [
                                "numeric_strategy",
                                "categorical_strategy",
                            ],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "remove_column_outliers",
                        "description": (
                            "Removes statistical IQR outliers from a specific"
                            " numeric column."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {"column_name": {"type": "string"}},
                            "required": ["column_name"],
                        },
                    },
                },
            ]

            response = client.chat.completions.create(
                model=groq_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an automated data engineering agent."
                            " Inspect the dataset health report. If the user"
                            " asks to fix/clean issues, call the appropriate"
                            " tools. Otherwise, explain the exact cleaning"
                            f" strategy.\n\n{dataset_context}"
                        ),
                    },
                    {"role": "user", "content": clean_instruction},
                ],
                tools=tools,
                tool_choice="auto",
            )

            msg = response.choices[0].message
            if msg.tool_calls:
              df_updated = st.session_state["df"].copy()
              actions_taken = []

              for tool_call in msg.tool_calls:
                fn_name = tool_call.function.name
                args = json.loads(tool_call.function.arguments or "{}")

                if fn_name == "drop_duplicate_rows":
                  before = len(df_updated)
                  df_updated = df_updated.drop_duplicates()
                  actions_taken.append(
                      f"Dropped {before - len(df_updated)} duplicate rows."
                  )

                elif fn_name == "impute_missing_values":
                  num_strat = args.get("numeric_strategy", "median")
                  cat_strat = args.get("categorical_strategy", "mode")
                  if num_strat == "drop" or cat_strat == "drop":
                    before = len(df_updated)
                    df_updated = df_updated.dropna()
                    actions_taken.append(
                        f"Dropped {before - len(df_updated)} rows with missing values."
                    )
                  else:
                    df_updated, lg1 = fill_numeric(df_updated, num_strat)
                    df_updated, lg2 = fill_mode(df_updated)
                    actions_taken.append(
                        f"Imputed numeric nulls with {num_strat} and"
                        f" categorical nulls with {cat_strat}."
                    )
                    actions_taken.extend(lg1 + lg2)

                elif fn_name == "remove_column_outliers":
                  col_name = args.get("column_name")
                  if (
                      col_name in df_updated.columns
                      and pd.api.types.is_numeric_dtype(df_updated[col_name])
                  ):
                    df_updated, lg = treat_outliers(
                        df_updated, [col_name], "remove", iqr_k
                    )
                    actions_taken.extend(
                        lg or [f"No outliers found in '{col_name}'."]
                    )

              if actions_taken and len(df_updated) > 0:
                commit(df_updated, [f"🛠️ AI Advisor: {a}" for a in actions_taken])
                st.success(
                    "✅ AI Agent executed:\n- " + "\n- ".join(actions_taken)
                )
              elif len(df_updated) == 0:
                st.error("❌ The proposed actions would remove every row — nothing applied.")
              else:
                st.info("The agent made no changes.")
            elif msg.content:
              st.markdown(clean_llm_text(msg.content))
          except Exception as e:
            st.error(f"Tool Calling Error: {e}")
