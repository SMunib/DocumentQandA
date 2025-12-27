from src.vectorstore import VectorStore
from src.search import RagSearch
from src.embedding import EmbeddingPipeline

if __name__ == "__main__":

   embeddingmanager = EmbeddingPipeline() 
   vector_store = VectorStore(embedding_manager=embeddingmanager)
   rag_search = RagSearch(vector_store=vector_store)
   print(f"Rag search initialized: {rag_search}")
   response = rag_search.search(query="What is the name of Katniss's sister?",score_threshold=0.1)
   print(f"Response: {response}")