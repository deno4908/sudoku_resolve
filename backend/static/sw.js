const CACHE_NAME = "sudoku-solver-offline-v14";
const SHELL_ASSETS = [
  "/",
  "/static/styles.css?v=14",
  "/static/app.js?v=14",
  "/static/offline_engine.js?v=14",
  "/static/icon.svg",
  "/static/manifest.json",
  "/static/models/sudoku_v3.onnx?v=14",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.pathname.startsWith("/api/") || url.pathname === "/health") {
    return;
  }

  // Cache-first for heavy static ONNX model & ONNX Runtime WASM CDN files so Airplane Mode works seamlessly!
  const isRuntimeAsset =
    url.pathname.endsWith(".onnx") ||
    url.pathname.endsWith(".wasm") ||
    url.hostname.includes("cdn.jsdelivr.net");

  if (isRuntimeAsset) {
    event.respondWith(
      caches.match(event.request).then((cached) => {
        if (cached) return cached;
        return fetch(event.request).then((resp) => {
          if (resp.ok || resp.type === "opaque") {
            const clone = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone)).catch(() => {});
          }
          return resp;
        });
      })
    );
    return;
  }

  // Network-first with cache fallback for HTML/CSS/JS shell
  event.respondWith(
    fetch(event.request)
      .then((resp) => {
        if (resp.ok && url.origin === self.location.origin) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(event.request))
  );
});
