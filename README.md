# Chat with your documents (RAG chatbot)

Ask questions about your own PDF or text files. Answers come from passages
retrieved from those files, with file name and page.

**Stack:** Python, Streamlit, Gemini API, ChromaDB, pypdf

## How it works
1. Text is read from each file and split into overlapping chunks.
2. Each chunk is turned into an embedding and stored in ChromaDB.
3. Your question is embedded and the 4 closest chunks are retrieved.
4. Gemini answers using only those chunks.

## Run it
1. Get a free API key at https://aistudio.google.com/apikey
2. In this folder:

       python -m venv .venv
       .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
       pip install -r requirements.txt
       streamlit run app.py

3. Paste the key in the sidebar, upload files, click **Process documents**, ask.

## Limits
- Scanned PDFs are not supported (no OCR).
- The index is kept in memory and is lost when the app restarts.
- The free tier has rate limits, and Google may use what you send to improve
  its products, so do not upload private documents.
