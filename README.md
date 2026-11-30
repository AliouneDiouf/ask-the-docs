# AskTheDocs

**Chat with any documentation from its `llms.txt`.**

Give AskTheDocs the `llms.txt` index of a documentation site: it collects the pages,
indexes them in a vector database, and answers your questions with a LangChain agent
that cites the pages it used.

Built with LangChain 1.x, OpenAI, Pinecone, Tavily and Streamlit.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?logo=openai&logoColor=white)
![Pinecone](https://img.shields.io/badge/Pinecone-000000)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)

## Demo

<a href="docs/demo.mp4"><img src="docs/demo.gif" alt="AskTheDocs demo: LangChain then Stripe documentation" width="860"></a>

*Live test (2× speed) on two documentation sites it had never seen: the LangChain docs, then
the Stripe docs. Each site is indexed from its `llms.txt` (100 pages), then the agent answers
with links to the pages it used, listed under **Sources**.*
[▶ Watch at normal speed](docs/demo.mp4) · The interface is titled *DocMind AI*.

## How it works

```
llms.txt ──> page links (same host, nested indexes) ──> Tavily Extract (page text)
                                                              │
                                            split into chunks (4,000 chars, 200 overlap)
                                                              │
                                   OpenAI embeddings ──> Pinecone (one namespace per site)
                                                              │
question ──> agent (create_agent) ──> retrieve_context tool ──┘
                     │
                     ▼
          answer in the user's language, with source URLs
```

**Ingestion** (`ingestion.py`)
- Reads the `llms.txt` index and follows its links to pages and nested indexes on the same
  host (up to 30 indexes). Large `llms-full.txt` files are skipped.
- Extracts the page text with Tavily, in batches of 20 URLs run concurrently.
- Splits the pages into chunks and stores their embeddings in Pinecone.

**Question answering** (`backend/core.py`)
- An agent built with `create_agent` has one tool, `retrieve_context`, which returns the
  4 closest chunks. The tool uses `response_format="content_and_artifact"`: the model reads
  the text, and the app gets the documents themselves to list the sources.
- The system prompt asks the agent to retrieve before answering, to cite real source URLs,
  to say when the evidence is not enough, and to treat retrieved text as evidence, never
  as instructions (a guard against prompt injection from web pages).

**Interface** (`main.py`)
- Streamlit chat: enter an `llms.txt` URL, index it, then ask questions. Sources are listed
  under each answer.

## Design choices

- **One namespace per documentation site.** The namespace is a hash of the normalised
  `llms.txt` URL, so several sites can share one Pinecone index without mixing their
  content, and each site keeps its own chat history.
- **Idempotent ingestion.** Each chunk's id is a hash of its source URL and content:
  indexing the same site again overwrites identical chunks instead of duplicating them.
- **Only public HTTPS sources.** URLs with credentials, non-standard ports or plain HTTP are
  rejected, and hosts that resolve to private addresses are refused. Redirects are not
  followed.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and API keys for OpenAI, Pinecone and Tavily
(free tiers are enough to try it).

```bash
git clone https://github.com/AliouneDiouf/ask-the-docs.git
cd ask-the-docs
uv sync
```

Copy `.env.example` to `.env` and fill in the keys. Then:

```bash
uv run create_index.py          # creates the Pinecone index (once)
uv run streamlit run main.py    # opens the app on http://localhost:8501
```

In the sidebar, keep the default `https://docs.langchain.com/llms.txt` or enter another
site's `llms.txt`, choose a page limit, click **Index documentation**, then ask questions.

Ingestion also runs from the command line, with `LLMS_TXT` from `.env`:

```bash
uv run python -c "import asyncio, ingestion; print(asyncio.run(ingestion.main(max_pages=10)))"
```

Start with a small page limit: every run uses Tavily credits and OpenAI embeddings.

## Limits

- Links that redirect, links to other domains and single `llms-full.txt` files are not
  supported.
- Re-indexing does not delete chunks from pages that have changed or disappeared.
- New vectors can take a few seconds to become searchable in Pinecone.
- This is a local prototype. Before exposing it to other users it would need
  authentication, quotas and stricter network controls; the private-address check is
  not a complete defence against server-side request forgery.
- Respect the licence and crawling policy of each documentation site.

## Next steps

- [ ] Evaluate retrieval and answers on a set of questions with known source pages
- [ ] Remove stale chunks when a page changes
- [ ] Limit concurrent Tavily requests for large sites
- [ ] Deploy a demo

## Credits

Started from the *Documentation Helper* project of Eden Marco's course
*LangChain & LangGraph AI Engineer: Agents, Agentic RAG & MCP* (Udemy). I rebuilt the
ingestion around `llms.txt`, and added per-site namespaces, idempotent chunk ids, the
URL safety checks, the source list in the interface and the prompt-injection guard.

## License

[Apache 2.0](LICENSE), like the course project it started from.

## Author

**Alioune Badara Diouf** — R&D Engineer, Computer Vision & Agentic AI ·
[GitHub](https://github.com/AliouneDiouf) ·
[LinkedIn](https://www.linkedin.com/in/alioune-badara-diouf-019036120)
