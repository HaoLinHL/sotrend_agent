import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "social-trends")
    APIFY_API_TOKEN = os.getenv("APIFY_API_TOKEN")

    @classmethod
    def validate(cls):
        required = [
            "OPENAI_API_KEY",
            "PINECONE_API_KEY",
            "APIFY_API_TOKEN",
        ]
        missing = [key for key in required if not getattr(cls, key)]
        if missing:
            raise ValueError(f"Missing required environment variables: {missing}")
