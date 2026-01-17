from pinecone import Pinecone, ServerlessSpec
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.schema import Document
from datetime import datetime
from typing import List
from .config import Config


class VectorStore:
    def __init__(self):
        self.pc = Pinecone(api_key=Config.PINECONE_API_KEY)
        self.embeddings = OpenAIEmbeddings(openai_api_key=Config.OPENAI_API_KEY)
        self.index_name = Config.PINECONE_INDEX_NAME
        self._ensure_index()
        self.vector_store = PineconeVectorStore(
            index=self.pc.Index(self.index_name),
            embedding=self.embeddings,
            text_key="content",
        )

    def _ensure_index(self):
        """Create Pinecone index if it doesn't exist."""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        if self.index_name not in existing_indexes:
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,  # OpenAI ada-002 embedding dimension
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

    def ingest_documents(self, documents: List[dict]) -> int:
        """Ingest documents into Pinecone with temporal metadata."""
        langchain_docs = []
        for doc in documents:
            metadata = doc.get("metadata", {})
            metadata["chunk_id"] = doc["id"]
            metadata["ingested_at"] = datetime.utcnow().isoformat()

            langchain_docs.append(
                Document(page_content=doc["content"], metadata=metadata)
            )

        if langchain_docs:
            self.vector_store.add_documents(langchain_docs)

        return len(langchain_docs)

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        filter_dict: dict | None = None,
    ) -> List[Document]:
        """Search for similar documents with optional metadata filtering."""
        return self.vector_store.similarity_search(query, k=k, filter=filter_dict)

    def temporal_search(
        self,
        query: str,
        start_date: str,
        end_date: str,
        k: int = 10,
    ) -> List[Document]:
        """Search within a specific time window for longitudinal analysis."""
        filter_dict = {
            "timestamp": {"$gte": start_date, "$lte": end_date},
        }
        return self.similarity_search(query, k=k, filter_dict=filter_dict)

    def get_baseline_data(
        self,
        query: str,
        baseline_period: str = "2024-01-01",
        k: int = 10,
    ) -> List[Document]:
        """Retrieve baseline (historical) data for delta comparison."""
        filter_dict = {"timestamp": {"$lte": baseline_period}}
        return self.similarity_search(query, k=k, filter_dict=filter_dict)
