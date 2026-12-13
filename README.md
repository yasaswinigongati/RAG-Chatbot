# 🎓 RAG Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **strictly from a supplied dataset**
(CSV or JSON). If the answer is not in the dataset it replies:

> I could not find this information in the provided dataset.

The bundled dataset is a College FAQ (`data/college_faq.csv`) for a fictional institution,
*Greenfield Institute of Technology*, covering admissions, fees, hostel, placements, academics and facilities.

## Architecture

```
User question
   │
   ▼
Sentence-Transformers embedding ──► FAISS index (cosine similarity, top-k)
                                          │
                                          ▼
                         similarity threshold ── nothing relevant ──► fixed fallback message
                                          │ (LLM is NOT called)
                                          ▼
                        relevant records + question ──► Groq / Ollama LLM
                                          │            (grounded system prompt)
                                          ▼
                         answer (refusal normalised) ──► Streamlit UI (+ sources & scores)
```

Two independent layers prevent hallucination:

1. **Retrieval gate** – records below the similarity threshold are discarded; if none remain, the fixed
   fallback is returned and the LLM is never called.
2. **Grounded prompt** – the LLM only sees the retrieved records, is told to use nothing else, and must reply with the
   exact fallback sentence when the context does not answer the question. Any reply containing the fallback
   sentence is normalised to exactly that sentence, so a refusal can't be diluted with outside knowledge.

## Features

- CSV/JSON loading with cleaning: whitespace normalisation, empty/incomplete row removal, duplicate removal
- One searchable document per record (long answers are chunked), each linked back to its dataset row
- `all-MiniLM-L6-v2` embeddings, FAISS exact cosine search, index persisted to disk and reused
- Top-k retrieval with an adjustable similarity threshold
- Groq (default) and Ollama LLM providers, with clear error handling (bad key, rate limit, offline)
- Streamlit chat UI: history, clear chat, loading spinner, retrieved sources with similarity scores,
  sample questions, **upload your own CSV/JSON**, model and retrieval settings
- Automated tests and an evaluation script that generates `test_report.md`

## Project structure

```
rag-dataset-chatbot/
├── app.py                  Streamlit UI
├── evaluate.py             runs data/test_questions.json and writes test_report.md
├── data/
│   ├── college_faq.csv     source dataset
│   └── test_questions.json 16 test cases (factual, paraphrased, out-of-dataset)
├── src/
│   ├── config.py           settings (env-overridable)
│   ├── data_loader.py      CSV/JSON loading
│   ├── preprocessing.py    cleaning, documents, chunking
│   ├── embeddings.py       Sentence Transformers wrapper
│   ├── vector_store.py     FAISS index + persistence
│   ├── retriever.py        top-k + threshold
│   ├── llm.py              Groq / Ollama + grounded prompt
│   └── chatbot.py          pipeline orchestration
├── tests/                  offline unit tests (pytest)
├── requirements.txt  .env.example  .gitignore  README.md  test_report.md
```

## Installation

Requires Python 3.10+ and an internet connection on first run (the ~90 MB embedding model is downloaded once).

```bash
cd rag-dataset-chatbot
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Configure the API key

1. Create a free account at <https://console.groq.com> and generate an API key.
2. Copy `.env.example` to `.env` and set `GROQ_API_KEY=...`.

The key is read from the environment and is never stored in the code. `.env` is git-ignored.
You can also paste a key into the app's sidebar for the current session.

*Prefer a local model?* Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, and choose
**ollama** as the provider in the sidebar (or set `LLM_PROVIDER=ollama`). No API key needed.

## Run

```bash
streamlit run app.py
```

Open the URL shown in the terminal (normally <http://localhost:8501>).

## Calibrate the similarity threshold (recommended, 1 minute)

The default `SIMILARITY_THRESHOLD=0.30` is a sensible starting point for `all-MiniLM-L6-v2` but should be
checked against your data:

```bash
python evaluate.py --retrieval-only
```

This needs no API key. It prints the best similarity score of every test question and suggests a threshold that
separates answerable from out-of-dataset questions. Set the chosen value in `.env`
(`SIMILARITY_THRESHOLD=0.35`, for example) or use the sidebar slider.

## Generate the test report

```bash
python evaluate.py
```

Runs all 16 test questions through the full pipeline (embeddings → FAISS → Groq) and writes the results,
including actual answers, retrieved rows, similarity scores, grounding check and PASS/FAIL, to `test_report.md`.

Run the unit tests (offline, no API key needed):

```bash
python -m pytest -q
```

## Sample questions

| Question | Expected behaviour |
|---|---|
| What is the admission eligibility for B.Tech Computer Science? | Answers: 10+2 with PCM, 60% aggregate, valid JEE Main / GIT-CET score |
| Does the institution help students find jobs? *(paraphrase)* | Retrieves the placement-support record and answers from it |
| Which programs can students study? *(paraphrase)* | Lists the courses |
| What is the hostel fee? | Rs. 75,000 (double) / Rs. 95,000 (single) per year |
| What is the hostel fee for international students? | Fallback – the dataset has no international-student fee |
| Does the college offer international student scholarships? | Fallback |
| What is the weather today? | Fallback (rejected by the retrieval gate; LLM not called) |

## Screenshots to capture for submission

Save into the `screenshots/` folder: (1) home page, (2) a successfully answered question with the
"Retrieved records" panel open, (3) a paraphrased question, (4) an out-of-dataset question showing the fallback.

## Design notes

- **Dataset cleaning** is reported in the app (rows loaded, duplicates, incomplete rows removed). The bundled CSV
  deliberately contains one duplicate, one whitespace-variant duplicate and one unanswered question, so the
  cleaning logic is exercised.
- **Embeddings are normalised**, so FAISS inner-product search equals cosine similarity.
- **The index is cached** under `index/`, keyed by a hash of the documents and model name, so it rebuilds
  automatically when the dataset changes and is never recomputed per question.
- **Limitations**: the threshold is a trade-off (too high rejects valid paraphrases, too low lets near-miss
  records through, where the prompt is the second defence). Questions that are *similar* to a record but ask
  about something different (for example, "international students") depend on the LLM following the
  prompt; a larger model such as `llama-3.3-70b-versatile` follows it more reliably than small ones.
  Available Groq models change over time; check the Groq model catalog and set `GROQ_MODEL` if needed.
