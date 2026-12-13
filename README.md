# RAG Dataset Chatbot

## What Is This Project?

This project is a Retrieval-Augmented Generation (RAG) chatbot built with Streamlit. It lets users
upload a CSV or JSON dataset, searches the dataset using FAISS semantic similarity, and uses an LLM
to answer questions using only the retrieved records. If the answer is not available in the dataset,
the chatbot returns:

```text
I could not find this information in the provided dataset.
```

## Run the Project Locally

```powershell
python -m streamlit run app.py
```
Live : https://rag-chatbot-jj3ykhkhdwbnvr5struubf.streamlit.app/
