const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");

const root = __dirname;
loadEnvFile(path.join(root, ".env"));

const port = process.env.PORT || 3000;
const defaultProvider = (process.env.AI_PROVIDER || "auto").toLowerCase();
const openaiModel = process.env.OPENAI_MODEL || "gpt-5.6-luna";
const ollamaModel = process.env.OLLAMA_MODEL || "dolphin-phi:latest";

const mimeTypes = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
  ".txt": "text/plain; charset=utf-8"
};

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host}`);

    if (req.method === "POST" && url.pathname === "/api/answer") {
      await handleAnswer(req, res);
      return;
    }

    if (req.method !== "GET") {
      sendJson(res, 405, { error: "Method not allowed" });
      return;
    }

    serveStatic(url.pathname, res);
  } catch (error) {
    sendJson(res, 500, { error: error.message || "Server error" });
  }
});

server.listen(port, () => {
  console.log(`Study RAG AI server running at http://localhost:${port}`);
  console.log(`AI provider: ${defaultProvider}`);
  console.log(`OpenAI model: ${openaiModel}`);
  console.log(`Ollama model: ${ollamaModel}`);
});

async function handleAnswer(req, res) {
  const body = await readJson(req);
  const question = String(body.question || "").trim();
  const matches = Array.isArray(body.matches) ? body.matches.slice(0, 5) : [];
  const requestedProvider = normalizeProvider(body.provider || defaultProvider);

  if (!question || !matches.length) {
    sendJson(res, 400, { error: "Question and retrieved context are required." });
    return;
  }

  const context = matches
    .map((match, index) => {
      const title = `${index + 1}. ${match.docName || "Document"} chunk ${match.index || "?"}`;
      return `${title}\n${String(match.text || "").slice(0, 1800)}`;
    })
    .join("\n\n");

  if (requestedProvider === "openai") {
    await answerWithOpenAi(question, context, res);
    return;
  }

  if (requestedProvider === "ollama") {
    await answerWithOllama(question, context, res);
    return;
  }

  if (hasOpenAiKey()) {
    const openaiResult = await tryOpenAi(question, context);
    if (openaiResult.ok) {
      sendJson(res, 200, openaiResult.payload);
      return;
    }
    console.log(`OpenAI unavailable, switching to Ollama: ${openaiResult.error}`);
  }

  await answerWithOllama(question, context, res);
}

async function answerWithOpenAi(question, context, res) {
  if (!hasOpenAiKey()) {
    sendJson(res, 400, {
      error: "OPENAI_API_KEY is not set. Use AI_PROVIDER=ollama for local AI or add an OpenAI API key."
    });
    return;
  }

  const result = await tryOpenAi(question, context);
  sendJson(res, result.status, result.ok ? result.payload : { error: result.error });
}

async function tryOpenAi(question, context) {
  const response = await fetchWithTimeout("https://api.openai.com/v1/responses", {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${process.env.OPENAI_API_KEY}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      model: openaiModel,
      store: false,
      instructions: [
        "You are an AI-powered study assistant using retrieval-augmented generation.",
        "Answer only from the provided study context.",
        "If the context does not contain the answer, say that the uploaded material does not include enough information.",
        "Use clear student-friendly language and include a short 'Sources' line with document chunk names."
      ].join(" "),
      input: `Question:\n${question}\n\nRetrieved study context:\n${context}`
    })
  }, 45000);

  const data = await response.json();
  if (!response.ok) {
    return {
      ok: false,
      status: response.status,
      error: data.error?.message || "OpenAI request failed"
    };
  }

  return {
    ok: true,
    status: 200,
    payload: {
      answer: data.output_text || "The AI returned an empty response.",
      model: openaiModel,
      provider: "openai"
    }
  };
}

async function answerWithOllama(question, context, res) {
  const prompt = [
    "You are an AI-powered study assistant using retrieval-augmented generation.",
    "Answer only from the provided study context.",
    "If the context does not contain the answer, say the uploaded material does not include enough information.",
    "Use clear student-friendly language.",
    "End with a short Sources line using the chunk names.",
    "",
    `Question:\n${question}`,
    "",
    `Retrieved study context:\n${context}`
  ].join("\n");

  let response;
  try {
    response = await fetchWithTimeout("http://127.0.0.1:11434/api/generate", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model: ollamaModel,
        prompt,
        stream: false,
        options: {
          temperature: 0.2
        }
      })
    }, 60000);
  } catch {
    sendJson(res, 503, {
      error: "Ollama is not running or did not answer in time. Start Ollama, use a smaller local model, or choose OpenAI."
    });
    return;
  }

  const data = await response.json();
  if (!response.ok) {
    sendJson(res, response.status, {
      error: data.error || `Ollama request failed for model ${ollamaModel}`
    });
    return;
  }

  sendJson(res, 200, {
    answer: data.response || "The local AI returned an empty response.",
    model: ollamaModel,
    provider: "ollama"
  });
}

function serveStatic(pathname, res) {
  const safePath = pathname === "/" ? "/index.html" : pathname;
  const filePath = path.normalize(path.join(root, safePath));

  if (!filePath.startsWith(root)) {
    sendJson(res, 403, { error: "Forbidden" });
    return;
  }

  fs.readFile(filePath, (error, content) => {
    if (error) {
      sendJson(res, 404, { error: "Not found" });
      return;
    }

    res.writeHead(200, {
      "Content-Type": mimeTypes[path.extname(filePath)] || "application/octet-stream"
    });
    res.end(content);
  });
}

function readJson(req) {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.on("data", (chunk) => {
      raw += chunk;
      if (raw.length > 1_000_000) {
        req.destroy();
        reject(new Error("Request body too large"));
      }
    });
    req.on("end", () => {
      try {
        resolve(JSON.parse(raw || "{}"));
      } catch {
        reject(new Error("Invalid JSON body"));
      }
    });
    req.on("error", reject);
  });
}

function sendJson(res, status, payload) {
  res.writeHead(status, { "Content-Type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(payload));
}

function normalizeProvider(provider) {
  const value = String(provider || "auto").toLowerCase();
  if (value === "local") return "ollama";
  if (value === "api") return "openai";
  return ["auto", "ollama", "openai"].includes(value) ? value : "auto";
}

function hasOpenAiKey() {
  const key = process.env.OPENAI_API_KEY || "";
  return key.startsWith("sk-") && !key.includes("your_") && !key.includes("replace_");
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);

  try {
    return await fetch(url, {
      ...options,
      signal: controller.signal
    });
  } finally {
    clearTimeout(timeout);
  }
}

function loadEnvFile(filePath) {
  if (!fs.existsSync(filePath)) return;

  const lines = fs.readFileSync(filePath, "utf8").split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;

    const separator = trimmed.indexOf("=");
    if (separator === -1) continue;

    const key = trimmed.slice(0, separator).trim();
    const rawValue = trimmed.slice(separator + 1).trim();
    if (!key || process.env[key]) continue;

    process.env[key] = rawValue.replace(/^["']|["']$/g, "");
  }
}
