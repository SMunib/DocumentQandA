from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from typing import List,Any
import numpy as np

class EmbeddingPipeline:

    def __init__(self,model_name:str = "all-MiniLM-L6-v2",chunk_size:int = 200,chunk_overlap:int = 30):
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)
        print(f"[INFO] loaded embedding model: {model_name}")

    def chunk_documents(self,documents:List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[INFO] chunked {len(documents)} documents into {len(chunks)} chunks")
        return chunks

    def embed_chunks(self,chunks:List[Any]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]
        print(f"[INFO] embedding {len(texts)} chunks........")
        embeddings = self.model.encode(texts,show_progress_bar=True)
        print(f"[INFO] embedded {len(texts)} chunks........")
        return embeddings

    def embed_query(self,query:str) -> np.ndarray:
        print(f"[INFO] embedding query: '{query}'")
        embedding = self.model.encode([query])[0]
        print(f"[INFO] embedded query: '{query}'")
        return embedding