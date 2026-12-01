const serverUrlEl = document.getElementById("server-url");
const statusEl = document.getElementById("status");

const params = new URLSearchParams(window.location.search);
const serverUrl = params.get("server_url") || "Unavailable";

serverUrlEl.textContent = serverUrl;
statusEl.textContent = serverUrl === "Unavailable" ? "Missing URL" : "Running";
