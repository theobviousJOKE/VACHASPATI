import torch
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFacePipeline 
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from vector_db import VectorDB
from engines_ import EmbeddingEngine
from utils import logger, force_gpu_cleanup

class RAGSystem:
    def __init__(self):
        self.model_id = "MODELS\QueAndAns" 
        self.pipeline = None
        self.vector_db = VectorDB()
        self.embed_engine = EmbeddingEngine() 

    def load_llm(self):
        if self.pipeline: return

        logger.info(f"🦖 Awakening {self.model_id}")
        force_gpu_cleanup()

        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=False
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map="cuda:0",
        )

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=2048, # Long answers
            temperature=0.1,
            return_full_text=False
        )
        
        self.pipeline = HuggingFacePipeline(pipeline=pipe)
        logger.info(f"✅ Ready.")


    def query(self, user_query, debug=True):
        # 1. Embed Query
        q_emb = self.embed_engine.get_embeddings([user_query])

        # 2. Vector Search
        results = self.vector_db.search(q_emb, k=5)
        if not results:
            return "No info found.", []

        # DEBUG: show top contexts
        if debug:
            print("\n================ TOP CONTEXTS ================")
            for i, r in enumerate(results, start=1):
                meta = r["metadata"]
                print(f"\n🔹 Rank {i}")
                print(f"Score     : {r['score']:.4f}")
                print(f"Book      : {meta['book']}")
                print(f"Page      : {meta['page']}")
                print(f"Sanskrit  : {meta['sanskrit'][:300]}")
                print(f"English   : {meta['english'][:300]}")
            print("==============================================\n")

        # 3. Load LLM
        self.load_llm()

        # 4. Prompt Construction
        context_str = "\n\n".join([
            f"[Rank {i+1} | Score: {r['score']:.4f} | "
            f"Source: {r['metadata']['book']}, Page {r['metadata']['page']}]\n"
            f"Sanskrit: {r['metadata']['sanskrit']}\n"
            f"English: {r['metadata']['english']}"
            for i, r in enumerate(results)
        ])

        prompt = ChatPromptTemplate.from_template("""
        <|begin_of_text|><|start_header_id|>system<|end_header_id|>
        You are a highly knowledgeable Sanskrit Scholar.
        Use ONLY the context below. Cite every claim.

        Context:
        {context}
        <|eot_id|><|start_header_id|>user<|end_header_id|>
        Question: {question}
        <|eot_id|><|start_header_id|>assistant<|end_header_id|>
        """)

        chain = prompt | self.pipeline
        response = chain.invoke({
            "context": context_str,
            "question": user_query
        })

        return response, results
