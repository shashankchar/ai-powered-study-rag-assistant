const state = {
  documents: [],
  chunks: [],
  vocabulary: new Map(),
  idf: new Map()
};

const stopWords = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
  "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their",
  "this", "to", "was", "were", "will", "with", "which", "you", "your"
]);

const els = {
  fileInput: document.querySelector("#fileInput"),
  docCount: document.querySelector("#docCount"),
  chunkCount: document.querySelector("#chunkCount"),
  docList: document.querySelector("#docList"),
  emptyLibrary: document.querySelector("#emptyLibrary"),
  clearBtn: document.querySelector("#clearBtn"),
  statusPill: document.querySelector("#statusPill"),
  conversation: document.querySelector("#conversation"),
  questionForm: document.querySelector("#questionForm"),
  questionInput: document.querySelector("#questionInput"),
  providerSelect: document.querySelector("#providerSelect"),
  summaryBtn: document.querySelector("#summaryBtn"),
  quizBtn: document.querySelector("#quizBtn"),
  sources: document.querySelector("#sources"),
  retrievalHint: document.querySelector("#retrievalHint")
};

loadState();
renderLibrary();

els.fileInput.addEventListener("change", async (event) => {
  const files = Array.from(event.target.files || []);
  if (!files.length) return;

  setStatus("Indexing");
  for (const file of files) {
    const text = await file.text();
    addDocument(file.name, text);
  }

  rebuildIndex();
  saveState();
  renderLibrary();
  setStatus("Ready");
  addMessage("assistant", `Indexed ${files.length} file${files.length === 1 ? "" : "s"}. Ask a question to retrieve grounded context.`);
  els.fileInput.value = "";
});

els.clearBtn.addEventListener("click", () => {
  state.documents = [];
  state.chunks = [];
  state.vocabulary.clear();
  state.idf.clear();
  saveState();
  renderLibrary();
  renderSources([]);
  setStatus("Ready");
  addMessage("assistant", "Library cleared. Upload fresh study material whenever you are ready.");
});

els.questionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = els.questionInput.value.trim();
  if (!question) return;
  answerQuestion(question);
  els.questionInput.value = "";
});

els.summaryBtn.addEventListener("click", () => {
  if (!ensureMaterial()) return;
  const summary = summarizeCorpus();
  addMessage("assistant", summary);
});

els.quizBtn.addEventListener("click", () => {
  if (!ensureMaterial()) return;
  addMessage("assistant", generatePracticeQuestions());
});

function addDocument(name, text) {
  const clean = normalizeWhitespace(text);
  if (!clean) return;

  const doc = {
    id: crypto.randomUUID(),
    name,
    text: clean,
    createdAt: new Date().toISOString()
  };

  state.documents.push(doc);
  const chunks = chunkText(clean, 115, 30).map((chunk, index) => ({
    id: `${doc.id}-${index}`,
    docId: doc.id,
    docName: name,
    index: index + 1,
    text: chunk,
    vector: new Map()
  }));

  state.chunks.push(...chunks);
}

function chunkText(text, targetWords, overlapWords) {
  const words = text.split(/\s+/).filter(Boolean);
  const chunks = [];
  let start = 0;

  while (start < words.length) {
    const end = Math.min(start + targetWords, words.length);
    chunks.push(words.slice(start, end).join(" "));
    if (end === words.length) break;
    start = Math.max(end - overlapWords, start + 1);
  }

  return chunks;
}

function rebuildIndex() {
  state.vocabulary = new Map();
  state.idf = new Map();
  const docFrequency = new Map();

  for (const chunk of state.chunks) {
    const unique = new Set(tokenize(chunk.text));
    for (const token of unique) {
      docFrequency.set(token, (docFrequency.get(token) || 0) + 1);
    }
  }

  Array.from(docFrequency.keys()).sort().forEach((token, index) => {
    state.vocabulary.set(token, index);
    const idf = Math.log((state.chunks.length + 1) / ((docFrequency.get(token) || 0) + 1)) + 1;
    state.idf.set(token, idf);
  });

  for (const chunk of state.chunks) {
    chunk.vector = vectorize(chunk.text);
  }
}

function vectorize(text) {
  const tokens = tokenize(text);
  const counts = new Map();
  for (const token of tokens) {
    counts.set(token, (counts.get(token) || 0) + 1);
  }

  const vector = new Map();
  for (const [token, count] of counts) {
    if (!state.vocabulary.has(token)) continue;
    vector.set(token, (count / tokens.length) * (state.idf.get(token) || 1));
  }

  return vector;
}

function tokenize(text) {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, " ")
    .split(/\s+/)
    .map((token) => token.trim())
    .filter((token) => token.length > 2 && !stopWords.has(token));
}

async function answerQuestion(question) {
  if (!ensureMaterial()) return;

  const providerRequest = parseProviderRequest(question);

  addMessage("user", question);
  const matches = retrieve(providerRequest.question, 3);
  renderSources(matches);

  if (!matches.length || matches[0].score < 0.04) {
    addMessage("assistant", "I could not find enough relevant information in the uploaded material to answer that confidently. Try uploading more notes or asking with different terms.");
    return;
  }

  setStatus("Thinking");
  const aiAnswer = await requestAiAnswer(providerRequest.question, matches, providerRequest.provider);
  setStatus("Ready");

  if (aiAnswer) {
    addMessage("assistant", aiAnswer);
    return;
  }

  const fallbackAnswer = composeAnswer(question, matches);
  addMessage("assistant", `${fallbackAnswer}\n\nAI mode is not connected, so this answer used the local fallback.`);
}

function retrieve(query, limit) {
  const queryVector = vectorize(query);
  return state.chunks
    .map((chunk) => ({
      ...chunk,
      score: cosineSimilarity(queryVector, chunk.vector)
    }))
    .filter((match) => match.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}

function cosineSimilarity(a, b) {
  let dot = 0;
  let aMag = 0;
  let bMag = 0;

  for (const value of a.values()) aMag += value * value;
  for (const value of b.values()) bMag += value * value;
  for (const [token, value] of a) {
    dot += value * (b.get(token) || 0);
  }

  if (!aMag || !bMag) return 0;
  return dot / (Math.sqrt(aMag) * Math.sqrt(bMag));
}

async function requestAiAnswer(question, matches, provider) {
  if (window.location.protocol === "file:") {
    return "";
  }

  try {
    const response = await fetch("/api/answer", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        question,
        provider,
        matches: matches.map(({ docName, index, text, score }) => ({
          docName,
          index,
          text,
          score
        }))
      })
    });

    const data = await response.json();
    if (!response.ok) {
      addMessage("assistant", `AI mode is not ready: ${data.error || "server error"}`);
      return "";
    }

    return `${data.answer}\n\nModel: ${data.provider} / ${data.model}`;
  } catch {
    addMessage("assistant", "AI mode is not reachable. Start the local server with npm start to use model-generated answers.");
    return "";
  }
}

function parseProviderRequest(rawQuestion) {
  const selected = els.providerSelect?.value || "auto";
  const match = rawQuestion.match(/^\s*use\s+(local|ollama|openai|api|auto)\s*:\s*(.+)$/i);
  if (!match) {
    return {
      provider: selected,
      question: rawQuestion
    };
  }

  const requested = match[1].toLowerCase();
  const provider = requested === "local" ? "ollama" : requested === "api" ? "openai" : requested;
  return {
    provider,
    question: match[2].trim()
  };
}

function composeAnswer(question, matches) {
  const sentences = matches.flatMap((match) =>
    splitSentences(match.text).map((sentence) => ({
      sentence,
      source: match.docName,
      score: cosineSimilarity(vectorize(question), vectorize(sentence)) + match.score
    }))
  );

  const selected = sentences
    .filter((item) => item.sentence.length > 45)
    .sort((a, b) => b.score - a.score)
    .slice(0, 4);

  const sourceNames = [...new Set(matches.map((match) => match.docName))].join(", ");
  const body = selected.length
    ? selected.map((item) => item.sentence).join(" ")
    : matches.map((match) => match.text).join("\n\n");

  return `Based on the retrieved study material, ${body}\n\nSources used: ${sourceNames}.`;
}

function summarizeCorpus() {
  const allText = state.documents.map((doc) => doc.text).join(" ");
  const sentences = splitSentences(allText);
  const corpusVector = vectorize(allText);

  const selected = sentences
    .map((sentence) => ({
      sentence,
      score: cosineSimilarity(corpusVector, vectorize(sentence))
    }))
    .filter((item) => item.sentence.length > 50)
    .sort((a, b) => b.score - a.score)
    .slice(0, 6)
    .map((item, index) => `${index + 1}. ${item.sentence}`);

  return selected.length
    ? `Summary of uploaded material:\n\n${selected.join("\n")}`
    : "The uploaded material is too short to summarize meaningfully.";
}

function generatePracticeQuestions() {
  const topChunks = state.chunks
    .map((chunk) => ({ ...chunk, weight: tokenize(chunk.text).length }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 5);

  const questions = topChunks.map((chunk, index) => {
    const keyPhrase = extractKeyPhrase(chunk.text);
    return `${index + 1}. Explain ${keyPhrase} using evidence from ${chunk.docName}.`;
  });

  return `Practice questions:\n\n${questions.join("\n")}`;
}

function extractKeyPhrase(text) {
  const tokens = tokenize(text);
  const counts = new Map();
  for (const token of tokens) counts.set(token, (counts.get(token) || 0) + 1);
  const top = Array.from(counts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([token]) => token);
  return top.length ? top.join(", ") : "the main concept";
}

function splitSentences(text) {
  return normalizeWhitespace(text)
    .split(/(?<=[.!?])\s+/)
    .map((sentence) => sentence.trim())
    .filter(Boolean);
}

function renderLibrary() {
  els.docCount.textContent = state.documents.length;
  els.chunkCount.textContent = state.chunks.length;
  els.emptyLibrary.hidden = state.documents.length > 0;
  els.docList.innerHTML = "";

  for (const doc of state.documents) {
    const chunkTotal = state.chunks.filter((chunk) => chunk.docId === doc.id).length;
    const li = document.createElement("li");
    li.innerHTML = `<strong>${escapeHtml(doc.name)}</strong><small>${chunkTotal} chunks indexed</small>`;
    els.docList.appendChild(li);
  }
}

function renderSources(matches) {
  els.sources.innerHTML = "";
  els.retrievalHint.textContent = matches.length ? `${matches.length} matches` : "No query yet";

  if (!matches.length) {
    els.sources.innerHTML = '<p class="muted">Relevant chunks will appear here with similarity scores after a question is submitted.</p>';
    return;
  }

  for (const match of matches) {
    const card = document.createElement("article");
    card.className = "source-card";
    card.innerHTML = `
      <strong>${escapeHtml(match.docName)} · Chunk ${match.index}</strong>
      <small>Similarity ${(match.score * 100).toFixed(1)}%</small>
      <p>${escapeHtml(match.text.slice(0, 360))}${match.text.length > 360 ? "..." : ""}</p>
    `;
    els.sources.appendChild(card);
  }
}

function addMessage(role, content) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  article.innerHTML = `<span>${role === "user" ? "You" : "Assistant"}</span><p>${escapeHtml(content)}</p>`;
  els.conversation.appendChild(article);
  els.conversation.scrollTop = els.conversation.scrollHeight;
}

function ensureMaterial() {
  if (state.chunks.length) return true;
  addMessage("assistant", "Upload at least one study document first so retrieval has material to search.");
  return false;
}

function normalizeWhitespace(text) {
  return text.replace(/\s+/g, " ").trim();
}

function setStatus(label) {
  els.statusPill.textContent = label;
}

function saveState() {
  const plain = {
    documents: state.documents,
    chunks: state.chunks.map(({ vector, ...chunk }) => chunk)
  };
  localStorage.setItem("study-rag-state", JSON.stringify(plain));
}

function loadState() {
  const raw = localStorage.getItem("study-rag-state");
  if (!raw) return;

  try {
    const saved = JSON.parse(raw);
    state.documents = saved.documents || [];
    state.chunks = saved.chunks || [];
    rebuildIndex();
  } catch {
    localStorage.removeItem("study-rag-state");
  }
}

function escapeHtml(value) {
  return value
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
