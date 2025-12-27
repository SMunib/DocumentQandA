from src.dataloader import DocumentLoader
from src.embedding import EmbeddingPipeline
from src.vectorstore import VectorStore

if __name__ == "__main__":
   
   document_loader = DocumentLoader("data")
   document_loader.load()
   print(f"Total documents loaded: {len(document_loader.documents)}")

   # Step 2: Chunk the documents
   embeddingmanager = EmbeddingPipeline()
   print(f"Embedding pipeline initialized: {embeddingmanager}")
   chunks = embeddingmanager.chunk_documents(documents=document_loader.documents)
   print(f"Total chunks: {len(chunks)}")

   # Step 3: Embed the chunks using the embedding manager
   embeddings = embeddingmanager.embed_chunks(chunks=chunks)

   # Step 4: Initialize the vector store
   vector_store = VectorStore(embedding_manager=embeddingmanager)
   print(f"Vector store initialized: {vector_store}")
   
   # Step 5: Add the documents to the vector store
   vector_store.add_documents(documents=chunks,embeddings=embeddings)
   print(f"Documents added to the vector store: {vector_store.collection.count()}")
