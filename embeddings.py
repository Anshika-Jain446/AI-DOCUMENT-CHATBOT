from sentence_transformers import SentenceTransformer

class EmbeddingModel:

    def __init__(self):
        print("Loading embedding model...")
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def embed_documents(self, texts):
        return self.model.encode(
            texts,
            convert_to_numpy=True
        )

    def embed_query(self, query):
        return self.model.encode(
            query,
            convert_to_numpy=True
        )