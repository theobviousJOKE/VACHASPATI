import streamlit as st
import os
import tempfile
from graph_pipeline import ingestion_app
from rag_chain import RAGSystem
from utils import logger
import database # Ensure DB is init

st.set_page_config(page_title="Vachaspati AI", layout="wide")
st.title("Vachaspati: Multi-Book Sanskrit Research")

# Ensure DB is ready
database.init_db()

# --- Sidebar ---
with st.sidebar:
    st.header("📚 Library Ingestion")
    uploaded_files = st.file_uploader("Upload Sanskrit PDFs", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Process Library"):
        if not uploaded_files:
            st.warning("Please upload files first.")
        else:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            total_files = len(uploaded_files)
            
            for idx, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {idx+1}/{total_files}: {uploaded_file.name}")
                
                # 1. Save Temp
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                
                # 2. Run Pipeline (OCR -> Sarvam -> Embed -> Index)
                try:
                    # Note: We don't need to pass file_hash here; 
                    # node_ocr calculates it from the temp file.
                    ingestion_app.invoke({
                        "pdf_path": tmp_path, 
                        "book_name": uploaded_file.name,
                        "pages_ocr": [],
                        "pages_translated": [],
                        "status": "START"
                    })
                    logger.info(f"✅ Finished: {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Failed {uploaded_file.name}: {e}")
                    logger.exception(f"Pipeline Failure on {uploaded_file.name}")
                finally:
                    os.remove(tmp_path)
                
                progress_bar.progress((idx + 1) / total_files)
            
            st.success("Library Processing Complete!")

# --- Main Query Interface ---
st.divider()

if "rag" not in st.session_state:
    st.session_state.rag = RAGSystem()

query = st.text_input("Ask a question across all books:")

if query and st.button("Search"):
    with st.spinner("Consulting Llama-70B..."):
        try:
            ans, sources = st.session_state.rag.query(query)
            
            st.markdown("### Answer")
            st.write(ans)
            
            st.markdown("### Sources")
            for s in sources:
                with st.expander(f"{s['metadata']['book']} (Page {s['metadata']['page']})"):
                    st.text(s['metadata']['sanskrit'])
                    st.caption(s['metadata']['english'])
        except Exception as e:
            st.error(f"Error: {e}")

# Logs
with st.expander("System Logs"):
    if os.path.exists("logs/system.log"):
        with open("logs/system.log", "r") as f:
            st.code(f.read()[-2000:])