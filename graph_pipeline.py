from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from engines import OCREngine, TranslationEngine, EmbeddingEngine
from vector_db import VectorDB
from utils import logger, save_translated_pdf  # Imported new function
import database

class IngestionState(TypedDict):
    pdf_path: str
    book_name: str
    file_hash: Optional[str]
    pages_ocr: List[dict]
    pages_translated: List[str]
    status: str

# Instantiate ONE VectorDB
vector_db = VectorDB()

# --- NODES ---

def node_ocr(state: IngestionState):
    # 1. Compute Hash
    file_hash = database.compute_file_hash(state["pdf_path"])
    state["file_hash"] = file_hash
    
    # 2. Check DB
    cached_data = database.get_book_state(file_hash)
    
    if cached_data and cached_data["ocr_data"]:
        logger.info(f"⏩ Cache Hit: Found existing OCR for {state['book_name']}")
        return {
            "file_hash": file_hash,
            "pages_ocr": cached_data["ocr_data"], 
            "status": "OCR_CACHED"
        }

    # 3. Run Engine
    ocr = OCREngine()
    res = ocr.process_pdf(state["pdf_path"])
    
    if not res:
        return {"status": "FAILED"}
    
    # 4. Save to DB
    database.save_ocr_result(file_hash, state["book_name"], res)
    
    return {"file_hash": file_hash, "pages_ocr": res, "status": "OCR_DONE"}

def node_translate(state: IngestionState):
    file_hash = state.get("file_hash")
    cached_data = database.get_book_state(file_hash)
    
    # 1. Check DB
    if cached_data and cached_data["trans_data"]:
        # Length check consistency
        if len(cached_data["trans_data"]) == len(state["pages_ocr"]):
            logger.info(f"⏩ Cache Hit: Found existing Translations for {state['book_name']}")
            return {
                "pages_translated": cached_data["trans_data"], 
                "status": "TRANS_CACHED"
            }

    # 2. Run Engine
    translator = TranslationEngine() 
    translations = translator.translate_pages(state["pages_ocr"])
    
    if translations is None:
        translations = []
    
    # 3. Save to DB
    database.save_translation_result(file_hash, translations)
    
    return {"pages_translated": translations, "status": "TRANS_DONE"}

# --- NEW NODE: Save PDF ---
def node_save_pdf(state: IngestionState):
    """
    Takes the translated text and creates a physical PDF file.
    """
    logger.info("📄 Creating English PDF copy...")
    if state["pages_translated"]:
        save_translated_pdf(state["book_name"], state["pages_translated"])
    
    return {"status": "PDF_CREATED"}


def node_index(state: IngestionState):
    embedder = EmbeddingEngine()

    texts_to_embed = []
    meta_list = []

    translated_pages = state.get("pages_translated") or []

    # 🔑 Load existing metadata
    existing_keys = set(
        (m["book"], m["page"]) for m in vector_db.metadata
    )

    for i, page in enumerate(state["pages_ocr"]):
        key = (state["book_name"], page["page_number"])

        # 🚫 Skip already indexed pages
        if key in existing_keys:
            continue

        skt = page["raw_text"]
        eng = translated_pages[i] if i < len(translated_pages) else ""

        combined = f"Sanskrit: {skt}\nEnglish: {eng}"

        texts_to_embed.append(combined)
        meta_list.append({
            "book": state["book_name"],
            "page": page["page_number"],
            "sanskrit": skt,
            "english": eng
        })

    if texts_to_embed:
        vectors = embedder.get_embeddings(texts_to_embed)
        vector_db.add_documents(vectors, meta_list)

    return {"status": "COMPLETED"}


# --- GRAPH ---
workflow = StateGraph(IngestionState)

# Add Nodes
workflow.add_node("ocr", node_ocr)
workflow.add_node("translate", node_translate)
workflow.add_node("save_pdf", node_save_pdf) # New Node
workflow.add_node("index", node_index)

# Set Logic Flow
workflow.set_entry_point("ocr")
workflow.add_edge("ocr", "translate")
workflow.add_edge("translate", "save_pdf") # Translate -> Save PDF
workflow.add_edge("save_pdf", "index")     # Save PDF -> Index
workflow.add_edge("index", END)

ingestion_app = workflow.compile()