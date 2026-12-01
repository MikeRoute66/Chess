const modeEl = document.getElementById("mode");
const statusEl = document.getElementById("status");
const startEl = document.getElementById("start");
const modeDescriptionEl = document.getElementById("mode-description");
const stockgptNodeRowEl = document.getElementById("stockgpt-node-row");
const stockgptNodeLimitEl = document.getElementById("stockgpt-node-limit");

const descriptions = {
  chatgpt: "Open the board with ChatGPT selected and copied moves applied from the clipboard.",
  stockgpt: "Choose a model to play against Stockfish.",
  "ai-mania": "Open a board where ChatGPT plays both sides from copied clipboard moves.",
  "chess-civ": "Open Alexandria with global coordinates and cross-board movement.",
};

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Request failed");
  }
  return payload;
}

function renderDescription() {
  modeDescriptionEl.textContent = descriptions[modeEl.value] || descriptions.chatgpt;
  stockgptNodeRowEl.style.display = modeEl.value === "stockgpt" ? "grid" : "none";
}

modeEl.addEventListener("change", renderDescription);
renderDescription();

startEl.addEventListener("click", async () => {
  statusEl.textContent = "Starting";
  startEl.disabled = true;
  try {
    const payload = await request("/api/start", {
      method: "POST",
      body: JSON.stringify({
        mode: modeEl.value,
        stockgpt_node_limit: modeEl.value === "stockgpt" ? Number(stockgptNodeLimitEl.value || 1000) : null,
      }),
    });
    window.location.href = payload.url;
  } catch (error) {
    statusEl.textContent = error.message;
    startEl.disabled = false;
  }
});
