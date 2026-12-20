// Offline support: keeps the app, both AI engines and the face detector on the device after the first visit.
const CACHE = "deeptrace-v3";
const CORE = [
 "./",
 "index.html",
 "manifest.json",
 "icon.svg",
 "lib/face-api.js",
 "lib/archivo.woff2",
 "samples/samples.json",
 "model/metrics.json",
 "model/detector/tiny_face_detector_model-weights_manifest.json",
 "model/detector/tiny_face_detector_model.bin",
 "model/face/model.json",
 "model/face/group1-shard1of2.bin",
 "model/face/group1-shard2of2.bin",
 "model/scene/model.json",
 "model/scene/group1-shard1of2.bin",
 "model/scene/group1-shard2of2.bin",
 "model/scene2/model.json",
 "model/scene2/group1-shard1of2.bin",
 "model/scene2/group1-shard2of2.bin"
];
self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(CORE)).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== CACHE).map(x => caches.delete(x)))).then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET" || !e.request.url.startsWith(self.location.origin)) return;
  e.respondWith(caches.match(e.request).then(hit => hit || fetch(e.request).then(res => {
    if (res.ok && !e.request.url.includes("/samples/")) { const c = res.clone(); caches.open(CACHE).then(x => x.put(e.request, c)); }
    return res; })));
});
