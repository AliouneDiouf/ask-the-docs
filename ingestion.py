import asyncio
import os
import re
import ssl
from typing import Any, Dict, List

import certifi
import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyExtract
from config import INDEX_NAME, EMBEDDING_MODEL, DEFAULT_URL, namespace_for, normalize_url
from urllib.parse import urljoin, urlsplit
import hashlib
import socket
import ipaddress

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


def check_public(url):
    url = normalize_url(url)
    host = urlsplit(url).hostname
    for entry in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(entry[4][0]).is_global:
            raise ValueError("Private or non-public addresses are not supported.")
    return url


def get_documentation_urls(source=DEFAULT_URL, max_pages=100):
    """Follow same-host Markdown links and nested text indexes."""
    source = check_public(source)
    host = urlsplit(source).hostname
    seen, pages, pending = set(), [], [source]
    while pending and len(seen) < 30 and len(pages) < max_pages:
        url = pending.pop(0)
        if url in seen:
            continue
        seen.add(url)
        response = requests.get(check_public(url), timeout=30, allow_redirects=False)
        if response.status_code != 200:
            raise ValueError(f"Index returned HTTP {response.status_code}: {url}")
        for link in re.findall(r"\[[^\]\n]+\]\(([^)\s]+)\)", response.text):
            target = urljoin(url, link).split("#", 1)[0]
            parsed = urlsplit(target)
            if parsed.scheme != "https" or parsed.hostname != host or parsed.username or parsed.password or parsed.port not in (None, 443):
                continue
            if parsed.path.endswith(".txt"):
                if "llms-full" not in parsed.path:
                    pending.append(target)
            elif target not in pages:
                pages.append(target)
            if len(pages) >= max_pages:
                break
    return pages


def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract."""
    return [urls[i : i + chunk_size] for i in range(0, len(urls), chunk_size)]


async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs with TavilyExtract."""
    log_info(f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs")
    response = await TavilyExtract().ainvoke(input={"urls": urls})
    results = response.get("results", [])
    log_success(f"TavilyExtract: Completed batch {batch_num} - {len(results)} pages")
    return results


async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain Document."""
    log_header("DOCUMENT EXTRACTION PHASE")
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_docs = []
    for batch_num, batch_results in enumerate(results, start=1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_num} failed - {batch_results}")
            continue
        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Skipping {result.get('url')} - no content")
                continue
            all_docs.append(
                Document(
                    page_content=result["raw_content"],
                    metadata={"source": result["url"]},
                )
            )
    log_success(f"TavilyExtract: Extracted {len(all_docs)} documents")
    return all_docs


async def index_documents_async(documents: List[Document], vectorstore, batch_size: int = 50):
    """Process documents in batches asynchronously."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"📚 VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"📦 VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            ids = [hashlib.sha256((d.metadata["source"] + "\n" + d.page_content).encode()).hexdigest() for d in batch]
            await asyncio.to_thread(vectorstore.add_documents, batch, ids=ids)
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True

    # Process batches concurrently
    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful != len(batches):
        raise RuntimeError(f"Only {successful}/{len(batches)} batches indexed.")


async def main(source=DEFAULT_URL, max_pages=100):
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(f"📄 llms.txt: Reading the documentation index from {source}", Colors.PURPLE)
    urls = await asyncio.to_thread(get_documentation_urls, source, max_pages)
    if not urls:
        raise ValueError("No documentation links found in the index.")
    log_success(f"llms.txt: Found {len(urls)} documentation pages")

    url_batches = chunk_urls(urls, chunk_size=20)
    all_docs = await async_extract(url_batches)

    if not all_docs:
        raise RuntimeError("No documents extracted.")

    # Split documents into chunks
    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    # Process documents asynchronously
    vectorstore = PineconeVectorStore(index_name=INDEX_NAME, embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL), namespace=namespace_for(source))
    await index_documents_async(splitted_docs, vectorstore, batch_size=100)

    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs found: {len(urls)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")
    return {"urls": len(urls), "documents": len(all_docs), "chunks": len(splitted_docs)}


if __name__ == "__main__":
    asyncio.run(main())