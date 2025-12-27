from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from typing import List

class DocumentLoader:
    def __init__(self, file_path):
        
        self.file_path = file_path
        self.documents = []
    # Loading the pdf documents
    def load(self):
        
        pdf_dir = Path(self.file_path)
        pdf_files: List[Path] = list(pdf_dir.glob("**/*.pdf"))
        print(f"Found {len(pdf_files)} pdf files to process.....")
        for pdf_file in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_file))
                pdf_documents = loader.load()

                for doc in pdf_documents:
                    doc.metadata['source_file'] = pdf_file.name
                    doc.metadata['file_type'] = 'pdf'
                
                self.documents.extend(pdf_documents)
                print(f"Loaded {len(pdf_documents)} pages")
            
            except Exception as e:
                print(f"Error: {e}")
        
        print(f"\n Total documents loaded: {len(self.documents)}")
        