# RAG Chatbot (Streamlit)

An interactive document question-answering chatbot built with **Streamlit**, **ChromaDB**, **Sentence Transformers**, **LangChain**, and **OpenRouter**.

## How It Works

1. Embeds user queries locally using `all-MiniLM-L6-v2` via `sentence-transformers`.
2. Retrieves the top 3 matching chunks from a persistent **ChromaDB** collection (`documents`) stored in `./chroma_db_fresh`.
3. Formats the retrieved context into a research-assistant prompt with `langchain_core.prompts.ChatPromptTemplate`.
4. Sends the prompt to `openai/gpt-4o-mini` via OpenRouter using `langchain_openai.ChatOpenAI`.
5. Displays the conversation history in a Streamlit chat interface (`ragApp.py`).

## Tech Stack

- **UI:** Streamlit
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Store:** ChromaDB (`./chroma_db_fresh`)
- **LLM Orchestration:** `langchain-core`, `langchain-openai` (OpenRouter endpoint)
- **Runtime:** Python 3.10.10 (see `runtime.txt`)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your OpenRouter API key via an environment variable (never commit API keys to source control):

```bash
export OPENROUTER_API_KEY="your-api-key-here"
```

Run the app:

```bash
streamlit run ragApp.py
```

## Project Files

- `ragApp.py` — Streamlit chat UI and RAG query pipeline.
- `requirements.txt` — Python dependencies.
- `runtime.txt` — Target Python version (`python-3.10.10`).
- `data/` — Sample source PDF (`Alizadeh-2014-BorderlandSasanianPolicies.pdf`).
- `Another_copy_of_Interactive_RAG_chatbot.ipynb` — Companion notebook used during development.
