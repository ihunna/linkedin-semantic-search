import os, json

from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

import openai
from pinecone import Pinecone

client_openai = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

pinecone_pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

INDEX_NAME = os.getenv("PINECONE_INDEX", "linkedin-profiles")

DIMENSION = 1536  # For text-embedding-ada-002
