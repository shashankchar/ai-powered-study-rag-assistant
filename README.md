# AI-Powered Study Assistant using RAG

A browser-based prototype for an educational Retrieval-Augmented Generation system. Students can upload study material, ask questions, retrieve relevant chunks, summarize their notes, generate practice questions, and use a local or OpenAI model for grounded answers.

## Features

- Local document upload for `.txt`, `.md`, `.csv`, and `.json` files
- Automatic chunking of uploaded study material
- TF-IDF-style vector indexing and cosine-similarity retrieval
- AI answers based on retrieved context through Ollama or OpenAI
- Local fallback answers when the AI server is not configured
- Retrieved source cards with similarity scores
- Summary and practice-question generation
- Local persistence with browser storage

## Run

### Local retrieval demo

Open `index.html` in a browser.

No package installation or API key is required for the fallback prototype.

### AI Mode

The app supports three modes:

- `Auto`: try OpenAI first when a valid API key is configured, then switch to Ollama if OpenAI fails
- `Local`: use Ollama only
- `OpenAI`: use the OpenAI API only

You can choose the mode in the app, or override it in a question:

```text
use local: what is network?
use openai: explain star topology
use auto: summarize unit 3
```

The `.env` default is:

```text
AI_PROVIDER=auto
OPENAI_API_KEY=your_new_api_key_here
OPENAI_MODEL=gpt-5.6-luna
OLLAMA_MODEL=dolphin-phi:latest
PORT=3000
```

Run:

```powershell
npm start
```

Then open:

```text
http://localhost:3000
```

The default local model is:

```text
dolphin-phi:latest
```

### OpenAI Only Mode

Set your OpenAI API key and provider, then start the local server.

Recommended: create a local `.env` file by copying `.env.example`, then replace `your_api_key_here` with your new API key.

```text
AI_PROVIDER=openai
OPENAI_API_KEY=your_new_api_key_here
OPENAI_MODEL=gpt-5.6-luna
PORT=3000
```

Then run:

```powershell
npm start
```

Then open:

```text
http://localhost:3000
```

Optional:

```powershell
$env:OPENAI_MODEL="gpt-5.6-luna"
```

Do not share API keys in chat, screenshots, source code, or public repositories. If a key is exposed, revoke it and create a new one.

## Project Structure

```text
.
├── index.html
├── style.css
├── app.js
├── server.js
├── package.json
├── .env.example
└── README.md
```

## Next Enhancements

- Add PDF parsing for lecture notes and textbooks
- Replace local TF-IDF retrieval with embeddings and FAISS
- Connect an LLM API for richer response generation
- Add source citations with page numbers
- Add multilingual support and personalized quizzes
