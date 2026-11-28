import os
import hashlib
from dotenv import load_dotenv
from urllib.parse import urlsplit, urlunsplit

load_dotenv()
INDEX_NAME = os.getenv("PINECONE_INDEX", "docmind-ai")
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-5.2")
DEFAULT_URL = os.getenv("LLMS_TXT", "https://docs.langchain.com/llms.txt")

def normalize_url(url):
    p = urlsplit(url.strip())
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.port not in (None, 443):
        raise ValueError("Enter a public HTTPS documentation index URL.")
    return urlunsplit((p.scheme, p.hostname.lower(), p.path or "/", p.query, ""))

def namespace_for(url):
    return "docs-" + hashlib.sha256(normalize_url(url).encode()).hexdigest()[:24]
