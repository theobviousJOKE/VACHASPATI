import torch
import pytesseract
import unicodedata
from PIL import Image
from pdf2image import convert_from_path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
from typing import List, Dict
from utils import logger, force_gpu_cleanup, gpu_disciplined
from tqdm import tqdm
import numpy as np
import os
import gc

# --- 1. OCR Engine (CPU) ---
class OCREngine:
    def __init__(self):
        logger.info("Initializing Tesseract OCR...")

    def normalize(self, text: str) -> str:
        return unicodedata.normalize("NFC", text)

    def process_pdf(self, pdf_path: str) -> List[Dict]:
        logger.info(f"Rasterizing PDF: {pdf_path}")
        try:
            images = convert_from_path(pdf_path)
        except Exception as e:
            logger.error(f"PDF Read Failed: {e}")
            return []

        results = []
        for i, img in enumerate(tqdm(images, desc="OCR Processing")):
            try:
                # Tesseract 'san' model
                data = pytesseract.image_to_data(img, lang="san", output_type=pytesseract.Output.DICT)
                
                # Filter low-confidence garbage
                words = []
                conf_sum = 0
                count = 0
                for j, text in enumerate(data["text"]):
                    if text.strip():
                        words.append(text)
                        conf_sum += int(data["conf"][j])
                        count += 1
                
                avg_conf = (conf_sum / count) if count > 0 else 0
                raw_text = self.normalize(" ".join(words))

                if raw_text:
                    results.append({
                        "page_number": i + 1,
                        "raw_text": raw_text,
                        "confidence": avg_conf
                    })
            except Exception as e:
                logger.error(f"Page {i+1} Failed: {e}")

        del images
        return results


class TranslationEngine:
    def __init__(self):
        # ---------------------------------------------------------
        # UPDATE THIS PATH TO YOUR LOCAL LLAMA 3.1 8B MODEL
        self.local_model_path = "MODELS\Translation"
        # ---------------------------------------------------------

        logger.info(f"⏳ Loading {self.local_model_path.split("/")[-1]}")

        if not os.path.exists(self.local_model_path):
            raise FileNotFoundError(f"❌ Model path not found: {self.local_model_path}")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.local_model_path,
                use_fast=True
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.local_model_path,
                device_map="auto"
            )

            # Required for LLaMA
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise

    @gpu_disciplined
    def translate_pages(self, pages: List[Dict]) -> List[str]:
        """Translate Sanskrit pages to English using LLaMA-3.1-8B."""
        logger.info("🚀 Starting Sanskrit → English Translation")
        translations = []

        for page in tqdm(pages, desc="Translating"):
            text = page.get("raw_text", "")
            if len(text.strip()) < 5:
                translations.append("")
                continue

            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert Sanskrit scholar and professional translator. "
                        "Translate Sanskrit accurately into fluent English."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "Translate the following Sanskrit text into English.\n"
                        "Output ONLY the translation.\n\n"
                        f"Sanskrit:\n{text}"
                    )
                }
            ]
            print(text)

            input_ids = self.tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                add_generation_prompt=True
            ).to(self.model.device)

            attention_mask = torch.ones_like(input_ids)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=512,
                    do_sample=False,
                    temperature=0.0,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            response_tokens = outputs[0][input_ids.shape[-1]:]
            translation = self.tokenizer.decode(
                response_tokens,
                skip_special_tokens=True
            ).strip()

            translations.append(translation)

        # --- CLEANUP ---
        del self.model
        del self.tokenizer
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        logger.info("✅ translation + cleanup complete")

        return translations


# --- 3. Embedding Engine ---
class EmbeddingEngine:
    def __init__(self):
        self.model_id = "sentence-transformers/LaBSE"
    
    @gpu_disciplined
    def get_embeddings(self, texts: List[str]):
        logger.info("Loading LaBSE for Embedding...")
        model = SentenceTransformer(self.model_id, device="cuda")
        
        embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
        
        # Cleanup
        del model
        force_gpu_cleanup()
        return embeddings