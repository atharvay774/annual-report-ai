"""
Annual Report AI — Streamlit Frontend

A chat-based interface for analyzing PDF annual reports using Gemini Vision.

Usage:
    1. pip install -r requirements.txt
    2. Set GEMINI_API_KEY in .env file
    3. streamlit run app.py

The app imports backend modules directly — no need to run the FastAPI server
separately. However, you can still run `uvicorn src.server:app` for API access.
"""

from __future__ import annotations

import sys
import os
import uuid

# ---------------------------------------------------------------------------
# Path setup — ensures imports work regardless of where streamlit is launched
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Load .env from project root BEFORE importing backend modules
from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

import streamlit as st

# Backend imports (lazy — only imported when functions are called)
def _import_query_engine():
    from src.query_engine import QueryEngine
    return QueryEngine

# ---------------------------------------------------------------------------
# Page configuration (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Annual Report AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        /* Hide Streamlit's default top padding on main content */
        .block-container {
            padding-top: 2rem;
        }
        /* Chat message spacing */
        .stChatMessage {
            padding: 0.5rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_API_KEY_PLACEHOLDERS = frozenset({
    "your_key_here", "your_key", "key_here",
    "api_key_here", "placeholder", "",
})


def _api_key_is_valid() -> bool:
    """Check that the Gemini API key is set and not a placeholder."""
    key = os.getenv("GEMINI_API_KEY", "")
    return bool(key.strip()) and key.strip() not in _API_KEY_PLACEHOLDERS


def _get_or_create_engine():
    """
    Get the QueryEngine from session state, or create one on first use.
    Returns (engine, error_message). Only one of them will be non-None.
    """
    if st.session_state.get("_engine_error"):
        return None, st.session_state._engine_error

    if st.session_state.get("engine") is not None:
        return st.session_state.engine, None

    try:
        QueryEngine = _import_query_engine()
        st.session_state.engine = QueryEngine()
        return st.session_state.engine, None
    except ValueError as exc:
        msg = str(exc)
        st.session_state._engine_error = msg
        return None, msg
    except Exception as exc:
        msg = f"Failed to initialize engine: {exc}"
        st.session_state._engine_error = msg
        return None, msg


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "engine" not in st.session_state:
    st.session_state.engine = None
if "_engine_error" not in st.session_state:
    st.session_state._engine_error = None
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "doc_filename" not in st.session_state:
    st.session_state.doc_filename = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 Annual Report AI")
    st.caption("Multimodal PDF Analysis with Gemini")

    st.divider()

    # --- API key status ---
    api_ok = _api_key_is_valid()
    if api_ok:
        st.success("✅ Gemini API key configured")
    else:
        st.error("❌ API key not configured")
        st.info(
            "1. Go to [aistudio.google.com](https://aistudio.google.com)\n"
            "2. Create a free API key\n"
            "3. Paste it into your `.env` file as `GEMINI_API_KEY=...`"
        )

    st.divider()

    # --- Document info (shown after analysis) ---
    if st.session_state.analysis:
        a = st.session_state.analysis
        st.subheader("📋 Document Summary")
        st.metric("Total Pages", a["total_pages"])
        st.metric("Charts Found", len(a.get("pages_with_charts", [])))
        st.metric("Tables Found", len(a.get("pages_with_tables", [])))
        st.metric("Analysis Time", f"{a.get('analysis_time_seconds', '?')}s")

        # Show detected pages
        chart_pages = a.get("pages_with_charts", [])
        table_pages = a.get("pages_with_tables", [])
        if chart_pages:
            st.caption(f"📊 Charts on pages: {', '.join(map(str, chart_pages))}")
        if table_pages:
            st.caption(f"📋 Tables on pages: {', '.join(map(str, table_pages))}")

        st.divider()

        # --- Clear / new document button ---
        if st.button("🗑️ Clear & Upload New", use_container_width=True, type="secondary"):
            engine, _ = _get_or_create_engine()
            if engine and st.session_state.session_id:
                engine.delete_session(st.session_state.session_id)
            st.session_state.engine = None
            st.session_state._engine_error = None
            st.session_state.session_id = None
            st.session_state.analysis = None
            st.session_state.chat_history = []
            st.session_state.doc_filename = None
            st.rerun()

    st.divider()
    st.caption("Built with FastAPI + Streamlit + Gemini")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
st.title("📄 Annual Report Analyzer")
st.markdown(
    "Upload any PDF annual report and ask natural-language questions about "
    "its **charts**, **tables**, **financials**, and **text** — "
    "powered by Google Gemini's multimodal vision."
)

# Guard: no API key
if not api_ok:
    st.warning(
        "⚠️ **Cannot proceed without an API key.** "
        "Please configure `GEMINI_API_KEY` in your `.env` file, then refresh."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_upload, tab_chat = st.tabs(["📤 Upload & Analyze", "💬 Ask Questions"])

# ===================================================================
# TAB 1 — Upload & Analyze
# ===================================================================
with tab_upload:

    uploaded_file = st.file_uploader(
        "Select a PDF file",
        type=["pdf"],
        label_visibility="visible",
        help="Accepts annual reports, 10-K filings, financial decks — any PDF.",
    )

    if uploaded_file is not None:
        # File info bar
        file_size_kb = uploaded_file.size / 1024
        file_size_mb = file_size_kb / 1024

        col_info, col_action = st.columns([3, 1])
        with col_info:
            st.info(
                f"📄 **{uploaded_file.name}** — "
                f"{'%.1f MB' % file_size_mb if file_size_mb >= 1 else '%.1f KB' % file_size_kb}"
            )
        with col_action:
            analyze_clicked = st.button(
                "🔍 Analyze",
                type="primary",
                use_container_width=True,
            )

        # --- Handle analyze click ---
        if analyze_clicked:

            # Guard: file too large
            if uploaded_file.size > 50 * 1024 * 1024:
                st.error(
                    f"❌ File is {file_size_mb:.1f} MB — exceeds the 50 MB limit. "
                    "Try a smaller file or compress the PDF."
                )
                st.stop()

            # Get engine
            engine, err = _get_or_create_engine()
            if err:
                st.error(f"❌ {err}")
                st.stop()

            # Clear previous session
            if st.session_state.session_id:
                try:
                    engine.delete_session(st.session_state.session_id)
                except Exception:
                    pass
                st.session_state.chat_history = []

            # Run analysis
            with st.status("🔍 Analyzing document...", expanded=True) as status:

                try:
                    st.write("📄 Reading PDF file...")
                    pdf_bytes = uploaded_file.getvalue()

                    st.write("🧠 Sending pages to Gemini for vision analysis...")
                    new_session_id = str(uuid.uuid4())

                    result = engine.ingest(
                        session_id=new_session_id,
                        pdf_bytes=pdf_bytes,
                    )

                    # Store results
                    st.session_state.session_id = new_session_id
                    st.session_state.analysis = result
                    st.session_state.doc_filename = uploaded_file.name

                    # Update status
                    status.update(
                        label="✅ Analysis Complete!",
                        state="complete",
                        expanded=True,
                    )

                    st.write(f"✅ Analyzed **{result['total_pages']}** pages in "
                             f"**{result.get('analysis_time_seconds', '?')}** seconds.")

                    if result.get("pages_with_charts"):
                        st.write(
                            f"📊 **Charts** detected on pages: "
                            f"{', '.join(map(str, result['pages_with_charts']))}"
                        )
                    if result.get("pages_with_tables"):
                        st.write(
                            f"📋 **Tables** detected on pages: "
                            f"{', '.join(map(str, result['pages_with_tables']))}"
                        )

                    st.balloons()

                except ValueError as exc:
                    status.update(label="❌ Invalid File", state="error")
                    st.error(f"❌ {exc}")
                except RuntimeError as exc:
                    status.update(label="❌ Processing Error", state="error")
                    st.error(f"❌ {exc}")
                except Exception as exc:
                    status.update(label="❌ Error", state="error")
                    st.error(f"❌ Unexpected error: {exc}")

    else:
        # No file uploaded — show instructions
        st.markdown(
            """
            ### How it works
            1. **Upload** a PDF annual report, 10-K filing, or financial deck
            2. **Click Analyze** — each page is rendered as an image and sent to Gemini
            3. **Ask questions** — switch to the "Ask Questions" tab to chat with your document

            ### Supported content
            - 📊 Bar charts, line charts, pie charts, trend graphs
            - 📋 Financial tables with numbers
            - 📝 Text, headers, footnotes, legends
            - 🏢 Company logos and branding
            """
        )

# ===================================================================
# TAB 2 — Ask Questions (chat interface)
# ===================================================================
with tab_chat:

    if not st.session_state.analysis:
        st.info("👆 Upload and analyze a PDF first, then come here to ask questions.")
        st.stop()

    st.markdown(
        f"**Document:** {st.session_state.doc_filename or 'Unknown'} "
        f"({st.session_state.analysis['total_pages']} pages)"
    )

    # --- Render chat history ---
    for msg in st.session_state.chat_history:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])
            if "pages" in msg:
                st.caption(f"📚 Pages referenced: {msg['pages']}")

    # --- Chat input ---
    question = st.chat_input(
        "Ask about the document... (e.g., What was the total revenue?)"
    )

    if question:
        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        # Get answer
        engine, err = _get_or_create_engine()
        if err:
            with st.chat_message("assistant"):
                st.error(f"Engine error: {err}")
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": f"❌ Error: {err}",
            })
        elif not st.session_state.session_id:
            with st.chat_message("assistant"):
                st.error("No active session. Please analyze a document first.")
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "❌ No active session.",
            })
        else:
            with st.chat_message("assistant"):
                with st.spinner("Analyzing..."):
                    try:
                        result = engine.query(
                            session_id=st.session_state.session_id,
                            question=question,
                        )

                        st.markdown(result["answer"])

                        pages_ref = result.get("pages_referenced", [])
                        if pages_ref:
                            st.caption(f"📚 Pages referenced: {pages_ref}")

                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "pages": pages_ref,
                        })

                    except KeyError as exc:
                        error_msg = f"Session not found: {exc}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": f"❌ {error_msg}",
                        })
                    except ValueError as exc:
                        error_msg = str(exc)
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": f"❌ {error_msg}",
                        })
                    except Exception as exc:
                        error_msg = f"Unexpected error: {exc}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": f"❌ {error_msg}",
                        })
