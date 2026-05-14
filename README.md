# 📊 Annual Report AI

> Multimodal AI for understanding financial documents. Upload any PDF annual report and ask natural-language questions about charts, tables, and text.

---

## 📋 Table of Contents
- [📊 Annual Report AI](#-annual-report-ai)
  - [📋 Table of Contents](#-table-of-contents)
  - [✅ Prerequisites](#-prerequisites)
  - [🚀 Quick Start](#-quick-start)
    - [1️⃣ Install dependencies](#1️⃣-install-dependencies)
    - [2️⃣ Configure API key](#2️⃣-configure-api-key)
    - [3️⃣a Run with Streamlit (recommended — full UI)](#3️⃣a-run-with-streamlit-recommended--full-ui)
    - [3️⃣b Run with FastAPI (API-only mode)](#3️⃣b-run-with-fastapi-api-only-mode)
  - [⚙️ How It Works](#️-how-it-works)
  - [🔌 API Endpoints (FastAPI mode)](#-api-endpoints-fastapi-mode)
    - [💻 Example API usage](#-example-api-usage)
  - [📁 Project Structure](#-project-structure)
  - [🎬 Screenshots](#-screenshots)
  - [🐛 Troubleshooting](#-troubleshooting)
  - [👨‍💻 Author](#-author)
  - [📜 License](#-license)

---

## ✅ Prerequisites

- 🐍 **Python 3.11+** (tested on 3.12)
- 🔑 **Google Gemini API key** — [Get one free](https://aistudio.google.com)

---

## 🚀 Quick Start

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Configure API key

Edit the `.env` file and replace `your_key_here` with your actual Gemini API key:

```
GEMINI_API_KEY=AIzaSy...
```

### 3️⃣a Run with Streamlit (recommended — full UI)

```bash
streamlit run app.py
```

Opens in your browser at `http://localhost:8501`

### 3️⃣b Run with FastAPI (API-only mode)

```bash
PYTHONPATH=. uvicorn src.server:app --reload --port 8000
```

Opens Swagger docs at `http://localhost:8000/docs`

---

## ⚙️ How It Works

1. 📤 **Upload** a PDF annual report
2. 🖼️ Each page is rendered as a high-resolution image using PyMuPDF
3. 🤖 Page images are sent to **Gemini 2.5 Flash-Lite** for vision-based analysis
4. ❓ Ask natural-language questions about charts, tables, financials, and text
5. 💡 Gemini answers using the visual context — like a human analyst

---

## 🔌 API Endpoints (FastAPI mode)

| Method | Endpoint | Description |
|--------|----------|-------------|
| 📮 POST | `/analyze` | Upload PDF, get session_id |
| 📮 POST | `/analyze/stream` | Upload PDF with SSE progress |
| 📮 POST | `/query` | Ask a question about the document |
| 📖 GET | `/sessions` | List active sessions |
| 🗑️ DELETE | `/sessions/{id}` | Delete a session |
| ❤️ GET | `/health` | Health check |

### 💻 Example API usage

```bash
# Upload a PDF
curl -X POST http://localhost:8000/analyze \
  -F "file=@annual_report.pdf"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc-123...", "question": "What was the total revenue?"}'
```

---

## 📁 Project Structure

```
annual-report-ai/
├── .env                    # Your API key (never commit)
├── .env.example            # Template for .env
├── .gitignore
├── .streamlit/
│   └── config.toml         # Streamlit theme & settings
├── README.md
├── app.py                  # Streamlit frontend
├── requirements.txt
├── sample_reports/         # Put test PDFs here
└── src/
    ├── __init__.py
    ├── pdf_processor.py    # PDF → page images (PyMuPDF)
    ├── gemini_client.py    # Gemini Vision API client
    ├── query_engine.py     # Session management & orchestration
    └── server.py           # FastAPI REST API
```

---

## 🎬 Screenshots


| ![Screenshot 1](assets/1.png) | ![Screenshot 2](assets/2.png) | ![Screenshot 3](assets/3.png) |

---

## 🐛 Troubleshooting

| ⚠️ Problem | ✅ Solution |
|---------|----------|
| `GEMINI_API_KEY not configured` | Edit `.env` and set your key |
| `ModuleNotFoundError: No module named 'src'` | Run from the project root, or set `PYTHONPATH=.` |
| `429 Resource Exhausted` | Free tier: 15 req/min. Wait or reduce concurrent calls |
| `PDF is password-protected` | Upload an unlocked version of the PDF |
| `Chart data is missing` | Increase `RENDER_ZOOM` in `pdf_processor.py` to `3.0` |

---

## 👨‍💻 Author

This project was developed to simplify the analysis of financial documents using multimodal AI. The tool leverages Google Gemini's vision capabilities to understand complex financial reports, making it easier for analysts and researchers to extract insights from annual reports.

**👤 Developer:** [@annual-report-ai](https://github.com/atharvay774)  
**📧 Email:** atharvay774@gmail.com 


---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License © 2026 Annual Report AI Contributors
```

---

<p align="center">
  <b>Made with ❤️ for financial analysis</b>
</p>

