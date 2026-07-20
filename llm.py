from langchain_ollama import ChatOllama


class LocalLLM:

    def __init__(self):

        self.llm = ChatOllama(
            model="llama3.2",
            temperature=0
        )

    def generate_answer(self, context, question):

        prompt = f"""
You are an intelligent AI assistant.

Answer ONLY from the given context.

If the answer is not present,
reply:

"I could not find this information in the document."

------------------------

Context:

{context}

------------------------

Question:

{question}

Answer:
"""

        response = self.llm.invoke(prompt)

        return response.content