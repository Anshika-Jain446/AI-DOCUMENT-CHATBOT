from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from langchain_ollama import ChatOllama



class RAGPipeline:


    def __init__(self):

        print("Loading embedding model...")


        self.embedder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )


        self.index = None

        self.chunks = []


        print("Loading Ollama...")


        self.llm = ChatOllama(
            model="llama3.2",
            temperature=0
        )



    def chunk_text(
        self,
        text,
        chunk_size=500,
        overlap=100
    ):


        chunks = []


        start = 0


        while start < len(text):

            end = start + chunk_size


            chunks.append(
                text[start:end]
            )


            start += chunk_size - overlap



        return chunks




    def build_index(self, text):


        self.chunks = self.chunk_text(text)


        if len(self.chunks) == 0:

            raise Exception(
                "No text found in document."
            )



        embeddings = self.embedder.encode(
            self.chunks,
            convert_to_numpy=True
        )


        dimension = embeddings.shape[1]


        self.index = faiss.IndexFlatL2(
            dimension
        )


        self.index.add(
            np.array(embeddings)
            .astype("float32")
        )





    def ask(
        self,
        question,
        language="English"
    ):


        query_embedding = self.embedder.encode(
            [question],
            convert_to_numpy=True
        )



        distances, indices = self.index.search(
            np.array(query_embedding)
            .astype("float32"),
            3
        )



        context = ""



        for idx in indices[0]:


            if idx < len(self.chunks):

                context += (
                    self.chunks[idx]
                    + "\n\n"
                )




        if language == "Spanish":


            instruction = """
Responde siempre en Spanish.

Usa solamente la información del contexto.

Si la respuesta no está en el documento, responde:
"No pude encontrar esta información en el documento."
"""


        else:


            instruction = """
Answer always in English.

Use only the information from the context.

If the answer is not available in the document, answer:
"I could not find this information in the document."
"""



        prompt = f"""
You are an AI document assistant.

{instruction}


Context:

{context}


Question:

{question}


Answer:
"""



        response = self.llm.invoke(
            prompt
        )


        return response.content