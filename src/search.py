from langchain_groq import ChatGroq
from typing import List,Dict
from src.vectorstore import VectorStore
from dotenv import load_dotenv
import os
load_dotenv()

class RagSearch:
    def __init__(self,vector_store:VectorStore,model_name:str = "llama-3.1-8b-instant"):
        
        self.vector_store = vector_store
        self.llm = ChatGroq(model_name=model_name,temperature=0.1,max_tokens=1024)
        groq_api_key = os.getenv("GROQ_API_KEY")
        print(f"[INFO] loaded llm: {model_name}")

    def search(self,query:str,k:int = 5,score_threshold:float = 0.0) -> str:

        results = self.vector_store.query(query,k=k,score_threshold=score_threshold)
        if not results:
            raise ValueError("No results found")
        
        context = "\n\n".join([doc['content'] for doc in results])
        if not context:
            raise ValueError("No context found")
        
        prompt = f"""
        You are a knowledgeable literary critic, well versed in the works of Suzane Collins, mainly the Hunger Games series.
        You are given a question and some relevant context from the Hunger Games series.
        Answer the question based on the context provided.
        Question: {query}
        Context: {context}
        Answer:
        """

        test_prompt = f"""
        Use the following context to answer the question concisely.
        Context: {context}
        Question: {query}
        Answer:
        """

        response = self.llm.invoke(prompt)
        return response.content