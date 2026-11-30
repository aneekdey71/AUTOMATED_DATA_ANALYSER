# 📊 Automated Data Analyzer & Visualization System

An interactive **Streamlit** web app that takes a raw CSV/Excel file and walks it through the full EDA workflow: **upload → audit → outlier inspection → cleaning → visualization → AI-assisted analysis → export**. Built with Python, Pandas, Plotly and the **Groq API** (LLM-powered cleaning and Q&A).

> 🔗 **Live demo:** _add your Streamlit Community Cloud link here_
> 🎥 **Demo video / GIF:** _add a screen recording here_
![App Screenshot 1](screenshots/Screenshot%201.png)
![App Screenshot 2](screenshots/Screenshot%202.png)
![App Screenshot 3](screenshots/Screenshot%203.png)
---

## ✨ Features

### 🏠 Overview & Outlier Check
- Upload CSV/Excel or load example datasets (Iris, Tips, Titanic)
- KPI cards: rows, columns, missing cells, duplicate rows, outliers
- `describe()` summary and a column-by-column **health audit** (dtype mismatches, non-null counts, null %, unique values)
- **Interactive box plots** per numeric column with IQR bounds, histograms, and the actual outlier rows (downloadable)
- Adjustable IQR sensitivity (k = 1.0 – 3.0)

### 🛠️ Data Cleaning & Quick-Fix
- Auto-fix data types (numbers/dates stored as text)
- Handle nulls (mean / median / mode / drop / fill-all) and duplicates
- Outlier treatment: **Remove (IQR)**, **Cap/Winsorize**, **Replace with Median**
- **✨ Groq AI Auto-Fix:** the LLM reads skewness, outlier counts, nulls and dtypes, picks a strategy per column, and the app executes it with a full change log
- Undo last change, restore original, cleaning log
- Export the cleaned data as **CSV** or **Excel (.xlsx)**

### 📈 Interactive Chart Builder
Bar, Pie, Line, Scatter, Histogram, Box plots and filtered tables, with row-range selection and colour grouping.

### 🤖 Groq AI Data Analyst
- Auto-generated executive summary
- Chat with your dataset (Data Q&A)
- Natural-language chart builder using **structured outputs (JSON schema)**
- AI cleaning advisor using **tool calling**

---

## 🛠️ Tech Stack
| Area | Tools |
|---|---|
| Language | Python 3 |
| Data | Pandas, NumPy |
| Visualization | Plotly, Seaborn (datasets) |
| UI | Streamlit |
| AI | Groq API (`openai/gpt-oss-120b`, structured outputs, tool calling) |
| Export | openpyxl / xlsxwriter |

---

## 🚀 Getting Started

```bash
# 1. Clone
git clone https://github.com/<your-username>/automated-data-analyzer.git
cd automated-data-analyzer

# 2. (Optional) virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run automated_data_analyzer.py
```

### 🔑 Groq API key
Get a free key at [console.groq.com](https://console.groq.com) and either paste it into the sidebar or set it as an environment variable:

```bash
export GROQ_API_KEY="gsk_..."   # Windows: set GROQ_API_KEY=gsk_...
```
Never commit your key. `.streamlit/secrets.toml` and `.env` are git-ignored.

*(Optional)* Put a looping `Dark.mp4` in the project root for the animated background; a gradient is used otherwise.

---

## 📂 Project Structure
```
automated-data-analyzer/
├── automated_data_analyzer.py   # main Streamlit app
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/                 # app screenshots
```

## 🧠 What I Learned
- Building an end-to-end EDA pipeline: auditing data quality, IQR-based outlier detection, imputation and winsorizing
- Managing state in Streamlit (`session_state`, undo/restore, caching)
- Integrating LLMs with structured outputs and tool calling for data cleaning decisions

## 🔮 Future Improvements
- Support for large files and database connections
- Automated PDF/HTML report export
- More outlier methods (Z-score, Isolation Forest)
- Feature engineering suggestions

## 👤 Author
**Aneek** — B.Tech CSE (AI/ML), Bangalore
[LinkedIn](https://linkedin.com/in/your-profile) · [GitHub](https://github.com/your-username)

## 📄 License
MIT
