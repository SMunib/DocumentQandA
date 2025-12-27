import chromadb
import os
import numpy as np
from typing import List,Any
import uuid
from src.embedding import EmbeddingPipeline

class VectorStore:
    def __init__(self, embedding_manager:EmbeddingPipeline,persist_directory:str = "vectorstore",collection_name:str = "pdf_collection"):

        self.collection_name = collection_name
        BASE_DIR = os.getcwd()
        self.persist_directory = os.path.join(BASE_DIR,persist_directory)
        self.client = None
        self.collection = None
        self.embedding_manager = embedding_manager
        self._initialize_store()
    
    def _initialize_store(self):

        try:
            os.makedirs(self.persist_directory,exist_ok=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"description":"Vector store for pdf documents embeddings"}
                )
            print(f"[INFO] Vector store initialized successfully in {self.persist_directory}")
            print(f"[INFO] Existing documents in the collection: {self.collection.count()}")

        except Exception as e:
            print(f"[ERROR] Failed to initialize vector store: {e}")
            raise
    
    def add_documents(self,documents:List[Any],embeddings:np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("number of documents must match number of embeddings")
        
        print(f"[INFO] Adding {len(documents)} documents to the vector store.....")

        ids = []
        metadatas = []
        document_texts = []
        embedding_list = []

        for i, (doc,embedding) in enumerate(zip(documents,embeddings)):

            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)

            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            document_texts.append(doc.page_content)
            embedding_list.append(embedding.tolist())

        try:
            self.collection.add(
                ids=ids,
                documents=document_texts,
                metadatas=metadatas,
                embeddings=embedding_list
            )

            print(f"[INFO] Added {len(documents)} documents to the vector store.....")
            print(f"Total documents in the collection: {self.collection.count()}")
        except Exception as e:
            print(f"[ERROR] Failed to add documents to the vector store: {e}")
            raise

    def query(self,query:str,k:int = 5, score_threshold:float = 0.0):

        print(f"Retrieving Documents for query: '{query}'")
        query_embedding = self.embedding_manager.embed_query(query)

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=k
            )
            retrieved_docs = []

            if results['documents'] and results['documents'][0]:

                documents = results['documents'][0]
                metadatas = results['metadatas'][0]
                distances = results['distances'][0]
                ids = results['ids'][0]

                for i, (doc_id,document,metadata,distance) in enumerate(zip(ids,documents,metadatas,distances)):
                    
                    similarity_score = 1 - distance
                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id':doc_id,
                            'content':document,
                            'metadata':metadata,
                            'similarity_score':similarity_score,
                            'distance':distance,
                            'rank':i+1
                        })
                print(f"Retrieved {len(retrieved_docs)} documents with score threshold {score_threshold}")
                return retrieved_docs
            else:
                print(f"No documents found with score threshold {score_threshold}")
                return []
        except Exception as e:
            print(f"[ERROR] Failed to query the vector store: {e}")
            raise