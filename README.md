# Apparel AI Knowledge Assistant

Employees and managers can ask questions about indexed apparel factory PDFs
and check answers against the original pages. The [interview walkthrough](#run-the-chat-demo)
uses a [three-page synthetic quality control SOP](docs/demo/Apparel-QC-SOP.pdf).

**Live demo** — Streamlit sends questions to FastAPI. ChromaDB retrieves
candidate passages and local Qwen selects verbatim excerpts through Ollama.
The application verifies the excerpts and adds the original PDF citations.

![Streamlit welcome screen and three suggested apparel questions](docs/demo/welcome.jpg)

## Features and architecture

- Extract and search PDF text locally, including page numbers after blank pages.
- Ask questions in Streamlit, through FastAPI or from the command line.
- Review cited pages separately from the wider set of retrieved passages.
- See an explicit insufficient-evidence message when no answer can be verified.

| Component | Technology and role |
| --- | --- |
| Indexing | Python 3.12 and PyMuPDF extract text and split each page into overlapping chunks. |
| Retrieval | ONNX Runtime runs MiniLM on the CPU. ChromaDB stores vectors and ranks passages by cosine similarity. |
| Answers | Ollama or an OpenAI-compatible server selects excerpts. Python verifies them and attaches PDF citations. |
| API | Uvicorn serves FastAPI. Pydantic validates requests and responses. |
| Interface | Streamlit sends questions to FastAPI using HTTPX and displays results in the current session. |
| Tests | Pytest uses synthetic documents, temporary indexes and mocked LLM responses. |

```text
PDF → extraction → page-level chunks → MiniLM → persistent ChromaDB
Streamlit → POST /api/chat → RAG pipeline ← local semantic search
                                ↓
                     model selects excerpts
                                ↓
             verified answer and page citations → Streamlit
```

## Windows PowerShell setup

Run commands from the project root. On a fresh checkout, create the environment
with 64-bit Python 3.12. **Skip the first command if `.venv` already exists.**
If the launcher cannot find Python, replace `py -3.12` with
`& "C:\path\to\python.exe"` using your interpreter's full path.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### Configure local Ollama for live answers

The verified setup uses Ollama 0.40.22 and the installed `qwen2.5:3b` model.
Start the Ollama desktop app if needed. If you use the CLI instead, run
`ollama serve` in a separate terminal only when the server is stopped.
Check the local service and confirm that the model list includes `qwen2.5:3b`.

```powershell
Invoke-RestMethod http://localhost:11434/api/version
(Invoke-RestMethod http://localhost:11434/api/tags).models | Select-Object name, size
```

FastAPI and the question CLI read the project-root `.env` if present.
PowerShell environment variables take precedence. To customize the defaults,
copy the template once and edit the local file. Never commit keys.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Use these settings in `.env`, preserving any existing credentials. Ollama
does not need an API key. Set only the server address as the base URL.
The Python client sends a non-streaming POST to `http://localhost:11434/api/chat`.

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:3b
LLM_BASE_URL=http://localhost:11434
APPAREL_DEMO=
```

| Variable | Local Ollama example | OpenAI-compatible Chat Completions |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `openai` |
| `LLM_MODEL` | `qwen2.5:3b` | Model ID served by your endpoint |
| `LLM_BASE_URL` | `http://localhost:11434` | API base including `/v1`, e.g. `http://127.0.0.1:8080/v1` |
| `LLM_API_KEY` | Unused | Optional bearer token if the server requires one |

Ollama uses `/api/chat`. The alternative appends `/chat/completions` to the
configured base. The selected server receives the question, qualifying
passages, filenames and page numbers. Use only approved endpoints for the
data and HTTPS for remote servers. There is no automatic provider fallback.

## Run the chat demo

**1. Use the existing index.** Skip this command if the bundled PDF is
already indexed. On a fresh checkout, index it from the project root
before starting FastAPI. The first run on a new machine needs internet
access to cache MiniLM. The PDF contains fictional procedures for interview
use only. It is not an approved factory policy.

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.index_pdf "docs/demo/Apparel-QC-SOP.pdf"
```

Expect three extracted pages and three indexed chunks. Re-indexing this
filename updates the same records. The demo scores below were measured
with only this PDF in the default store.

**2. Start FastAPI in live mode** in the first PowerShell window. Stop
any previous preview server with Ctrl+C before starting the live server.
Clear a previous shell override so the blank `APPAREL_DEMO` in `.env` applies.

```powershell
$env:APPAREL_DEMO = $null
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**3. Start Streamlit** in a second PowerShell window from the same directory.

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open [the chat](http://127.0.0.1:8501). If FastAPI runs elsewhere, set
`$env:CHAT_API_URL` in the Streamlit terminal to the full chat endpoint
before starting Streamlit. It defaults to `http://127.0.0.1:8000/api/chat`.
Stop each server with Ctrl+C in its own window.

**4. Walk through the three questions.** Choose a suggestion or type your
question and press Enter. Use **New chat** to return to the suggestions.
The table summarizes the excerpts Qwen selected from `Apparel-QC-SOP.pdf`
during the live Streamlit and FastAPI check. Each excerpt was checked
against its retrieved chunk and original PDF page. Scores are the top
cosine similarities, rounded to three decimals.

| Question | Procedure summary | PDF page | Score |
| --- | --- | ---: | ---: |
| What is the fabric inspection procedure? | Check rolls under even lighting for holes, stains and shade changes. Mark defects with removable tape and log their positions against the roll ID. | 1 | 0.699 |
| How should I check seam quality? | Compare both sides with the approved sample. Check for skipped stitches, puckering, open seams and misaligned intersections with the garment flat. | 2 | 0.629 |
| What are the packing requirements for finished garments? | Match size and colour to the order, follow the folding guide, verify the barcode and count units before sealing. | 3 | 0.535 |

**Cited pages** lists the original filename and 1-based PDF page for each
verified source. **Retrieval details** shows candidate passages and similarity
scores, including candidates that did not support the answer. **New chat**
clears the displayed conversation without changing the index.

To verify the live API independently of Streamlit, run this in another
PowerShell window while FastAPI is running. For the bundled SOP, expect
`Apparel-QC-SOP.pdf`, page 1, and no retrieval-preview label.

```powershell
$body = @{ question = "What is the fabric inspection procedure?" } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/chat" -ContentType "application/json" -Body $body
$result.answer
$result.sources
```

**5. Check insufficient evidence.** Ask “How many paid vacation days do employees
receive each year?” The best score in this run was 0.083, below the 0.35
cutoff. The pipeline skipped the provider and returned no cited pages.

> The indexed documents do not provide enough evidence to answer this question.

### Optional retrieval preview

For a model-free demonstration, set `$env:APPAREL_DEMO = "retrieval"` before
starting FastAPI. This API-only mode quotes the **Procedure** paragraph
from the first qualifying passage if it belongs to the bundled SOP. It
cannot assess whether that paragraph fully answers a specific question.
The [preview screenshot](docs/demo/fabric-inspection.jpg) and
[expanded retrieval details](docs/demo/retrieval.jpg) show the
`Retrieval preview (no LLM)` label. A provider error never enables preview.

## FastAPI endpoints

Interactive documentation is available at [Swagger UI](http://127.0.0.1:8000/docs).

| Method and path | Request | Result |
| --- | --- | --- |
| `GET /health` | No body | HTTP 200 with `{"status":"ok"}`. This checks API availability only. |
| `POST /api/chat` | JSON with a nonblank string `question` | HTTP 200 with the answer, cited sources and retrieval results. |

In normal provider mode, an empty index returns HTTP 200 with this response.

```json
{
  "question": "What is the fabric inspection procedure?",
  "answer": "The indexed documents do not provide enough evidence to answer this question.",
  "sources": [],
  "retrieved_chunks": [],
  "similarities": []
}
```

Each entry in `sources` contains `source_filename` and `page_number`.
Each retrieved chunk also includes `chunk_id`, `chunk_index`, `total_pages`,
`character_count`, `text` and `similarity`. The `similarities` array follows
the same order as the chunks. Uncited candidates can still appear when
evidence is insufficient.

- **422** indicates invalid input, including a missing or whitespace-only question.
- **503** indicates a model configuration, connection or response error.
  Check the returned `detail`, model name and provider address.

## Ask from the command line

```powershell
.\.venv\Scripts\python.exe -m app.rag.ask "What is the fabric inspection procedure?"
```

The CLI uses the index and configured LLM directly. The API preview setting
does not affect it. Use the same `--store PATH` for indexing,
search and CLI questions if you want a separate database. FastAPI uses the default store.

### How the RAG pipeline answers

1. `app.rag.rag_pipeline.ask(question, store)` requests the three closest
   chunks from the existing ChromaDB index. It skips scores below 0.35 and
   screens for obvious instructions aimed at the model. If nothing qualifies,
   the pipeline reports insufficient evidence without calling a provider.
2. The model receives a separate system policy and a JSON message containing
   the question and numbered, untrusted evidence. Ollama uses a JSON schema
   for the selected passage IDs and contiguous excerpts. The model can
   return an empty list when the evidence cannot answer.
3. The application verifies each excerpt against its referenced chunk and
   adds the filename and page from the index. Unsupported excerpts or invalid
   references produce an insufficient-evidence response with no citations.
   Provider failures and malformed responses produce a CLI error.

The function returns `question`, `answer`, `sources`, `retrieved_chunks` and
`similarities`. The last two include all candidates, even those excluded
from the prompt. Only cited pages appear in `sources`.

## Current limitations

This local demo has no authentication. Keep both servers on loopback.
Conversation history lasts for the Streamlit session. Each question is
answered independently, so include the context needed in each question.
Scanned pages require OCR, which is outside the current implementation.

Similarities measure retrieval relevance. They do not measure answer confidence.
The cutoff is a demo heuristic. Exact matching can reject paraphrases or
steps split across chunks. Quoting prevents new wording but cannot guarantee
relevance, completeness or the accuracy of an SOP. Prompt-injection screening
is limited. Check the cited page before relying on a procedure.

## Index and search a PDF

Run semantic search without starting the chat servers or an LLM.

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.index_pdf "docs/demo/Apparel-QC-SOP.pdf"
.\.venv\Scripts\python.exe -m app.retrieval.search "What is the fabric inspection procedure?"
```

Indexing reports the filename, total pages, pages with extractable text,
and generated and indexed chunk counts. Search returns up to three matches
with their text, filename, original page number and cosine similarity
(`1 - distance`). Higher scores mean closer matches. Even an unrelated
question can return matches, so check the source text.

### How the local index works

1. PyMuPDF reads pages in order. Each page is split into windows of up to
   1,000 characters with a 150-character overlap. Windows may split words.
   Whitespace-only windows are skipped. Chunks never cross pages or PDFs.
2. Chroma's `ONNXMiniLM_L6_V2` runs `all-MiniLM-L6-v2` on the CPU for both
   passages and queries. The first embedding downloads the model to
   `data/vectorstore/models/` (about 80 MiB compressed). Later runs work
   offline. No API key or paid service is needed. The model embeds up to
   256 tokens per input. Chroma retains the full original chunk text.
3. ChromaDB's persistent client stores 384-dimensional vectors, text and
   page metadata in the `apparel_minilm` collection under `data/vectorstore/`.
   The index uses cosine distance. Both commands accept `--store PATH` for
   a separate database. The project model cache is shared.
4. A SHA-256 ID uses the filename, 1-based page number and zero-based chunk
   position within the page. Re-indexing updates matching IDs and removes
   stale chunks for that filename. **Use distinct filenames** for different
   documents, even across directories. A blank replacement removes all
   previous chunks for that filename.

To switch models in Python, pass a Chroma-compatible embedding function to
`VectorStore(embedding_function=my_model, collection_name="apparel_alternate")`
from `app.retrieval.vector_store`. Use a new collection for each model,
re-index the PDFs, and use the same settings for search. The CLI uses MiniLM.
This local prototype is intended for one writer at a time.

## Extract PDF text

Run these commands in PowerShell from the project root. Replace the example
path with a synthetic or authorized public PDF. No server is needed.

```powershell
.\.venv\Scripts\python.exe -m app.ingestion.pdf_processor "docs/demo/Apparel-QC-SOP.pdf"
```

The command prints a JSON array in original page order. Python callers can
use the same records directly.

```python
from app.ingestion.pdf_processor import extract_pdf

pages = extract_pdf("docs/demo/Apparel-QC-SOP.pdf")
for page in pages:
    print(page["source_filename"], page["page_number"], page["has_text"])
```

Each record includes the original `source_filename`, 1-based `page_number`,
`total_pages`, and PyMuPDF's extracted `text`. The `character_count` includes
spaces and line breaks. Blank and whitespace-only pages retain their place
with `has_text` set to false. Treat extracted text as untrusted data.

### Limits and errors

- Image-only scans need future OCR. A page without extractable text may
  contain a scanned image. Plain text may lose table or column layout.
- Empty, invalid, repaired, or password-protected PDFs raise
  `PDFProcessingError`. Missing paths raise `FileNotFoundError`.
- Page extraction exceptions and MuPDF warnings stop processing and identify
  the page. This conservative check can reject readable pages with warnings.
  Run one extraction at a time because MuPDF shares its warning buffer.

## Run the tests

The tests use synthetic PDFs and temporary databases. They use real MiniLM
embeddings and need internet access if the model is not cached. LLM responses
are mocked, so the suite requires neither a running chat server nor API keys.

```powershell
$env:APPAREL_DEMO = $null
.\.venv\Scripts\python.exe -m pytest -v
```

## Project status

P0 through P5 are implemented. All 28 automated tests passed. A separate
live check used Streamlit's test runner, a running FastAPI server, the
existing ChromaDB index and Ollama with `qwen2.5:3b`. All three SOP answers
matched their cited pages. The unrelated leave question returned insufficient
evidence without citations. The test suite itself still mocks LLM responses.

| Stage | Scope |
| --- | --- |
| P0 | Project setup and FastAPI health check with Uvicorn |
| P1 | PDF text extraction with PyMuPDF and page references |
| P2 | Chunking, configurable embeddings, and ChromaDB storage |
| P3 | Retrieval and evidence-based answers with a configurable LLM provider |
| P4 | Question-answering API and Streamlit chat |
| P5 | Essential Pytest coverage and interview demo |

Use only synthetic or authorized public documents for demos. Git ignores local
files in `data/documents/` and `data/vectorstore/` except for directory placeholders.
