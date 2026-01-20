import sqlite3
import hashlib
import json
import os
from typing import Optional, Dict, List
from utils import logger

DB_PATH = "library.db"

def init_db():
    """Initializes the SQLite database with the required schema."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Table to store book processing states
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS books (
        file_hash TEXT PRIMARY KEY,
        filename TEXT,
        ocr_json TEXT,
        trans_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    conn.commit()
    conn.close()

def compute_file_hash(file_path: str) -> str:
    """Generates a SHA-256 hash of the file content."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        # Read in chunks to handle large PDFs efficiently
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def get_book_state(file_hash: str) -> Optional[Dict]:
    """Retrieves cached OCR and Translation data if available."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT filename, ocr_json, trans_json FROM books WHERE file_hash = ?", (file_hash,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            "filename": row[0],
            "ocr_data": json.loads(row[1]) if row[1] else None,
            "trans_data": json.loads(row[2]) if row[2] else None
        }
    return None

def save_ocr_result(file_hash: str, filename: str, ocr_data: List[Dict]):
    """Saves the OCR result to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Upsert logic: Insert or Ignore, then Update
    # Using simple logic: Check existence first to keep it generic across sqlite versions
    cursor.execute("SELECT 1 FROM books WHERE file_hash = ?", (file_hash,))
    exists = cursor.fetchone()
    
    ocr_json = json.dumps(ocr_data)
    
    if exists:
        cursor.execute("UPDATE books SET ocr_json = ? WHERE file_hash = ?", (ocr_json, file_hash))
    else:
        cursor.execute("INSERT INTO books (file_hash, filename, ocr_json) VALUES (?, ?, ?)", 
                       (file_hash, filename, ocr_json))
    
    conn.commit()
    conn.close()
    logger.info(f"💾 OCR data saved to DB for {filename} ({file_hash[:8]}...)")

def save_translation_result(file_hash: str, trans_data: List[str]):
    """Saves the Translation result to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    trans_json = json.dumps(trans_data)
    cursor.execute("UPDATE books SET trans_json = ? WHERE file_hash = ?", (trans_json, file_hash))
    
    conn.commit()
    conn.close()
    logger.info(f"💾 Translation data saved to DB for hash {file_hash[:8]}...")

# Initialize on module load
if not os.path.exists(DB_PATH):
    init_db()