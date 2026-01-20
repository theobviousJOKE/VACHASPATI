import faiss
import pickle
import os
import numpy as np
from utils import logger

class VectorDB:
    def __init__(self, index_path="faiss_index.bin", meta_path="meta.pkl"):
        self.index_path = index_path
        self.meta_path = meta_path
        self.dimension = 768 # LaBSE dimension
        self.index = None
        self.metadata = []

        if os.path.exists(index_path):
            self.load()
        else:
            # Inner Product (Cosine Similarity for normalized vectors)
            self.index = faiss.IndexFlatIP(self.dimension)

    def add_documents(self, embeddings: np.ndarray, metas: list):
        if self.index is None:
             self.index = faiss.IndexFlatIP(self.dimension)
        
        # Normalize for Cosine Similarity
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        self.metadata.extend(metas)
        self.save()
        logger.info(f"Added {len(metas)} documents to index.")

    def search(self, query_vector: np.ndarray, k=3):
        faiss.normalize_L2(query_vector)
        distances, indices = self.index.search(query_vector, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                results.append({
                    "score": float(dist),
                    "metadata": self.metadata[idx]
                })
        return results

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self):
        self.index = faiss.read_index(self.index_path)
        with open(self.meta_path, "rb") as f:
            self.metadata = pickle.load(f)