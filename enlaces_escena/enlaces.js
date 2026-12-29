// No site or history permissions. Clicking the extension on the local dashboard
// starts an observer. Only the tab created by this session can change tracks.
const LOCAL = /^http:\/\/localhost:[1-9]\d{0,4}\/[\w-]{32}\/$/;
const enlace = id => "https://www.youtube.com/watch?v=" + id;

chrome.action.onClicked.addListener(tab => {
  if (LOCAL.test(tab.url || "")) {
    chrome.scripting.executeScript({target: {tabId: tab.id}, files: ["local.js"]})
      .catch(() => {}); // The tab may have closed just after the click.
  }
});

// The worker can sleep between scenes. Keep only the IDs, the last request
// and the loading state until the browser closes.
let sesion;
let cola = chrome.storage.session.get("sesion").then(datos => { sesion = datos.sesion; });
function enOrden(tarea) {
  cola = cola.then(tarea).catch(async () => {
    await soltar("error");
    return false;
  });
  return cola;
}
function guardar() {
  return chrome.storage.session.set({sesion});
}
function avisar(s, estado, video = "") {
  return chrome.tabs.sendMessage(s.local, {estado, video}, {documentId: s.documento});
}
async function soltar(estado = "cerrado") {
  if (!sesion) return;
  const anterior = sesion;
  sesion = null;
  await chrome.storage.session.remove("sesion");
  await avisar(anterior, estado).catch(() => {});
}

async function navegar() {
  if (sesion.fase !== "lista" || sesion.video === sesion.pendiente) {
    return guardar();
  }
  const ficha = await chrome.tabs.get(sesion.musica);
  if (ficha.status !== "complete" || ficha.discarded) return soltar();
  sesion.fase = "ordenada";
  sesion.video = sesion.pendiente;
  await chrome.tabs.update(sesion.musica, {url: enlace(sesion.video)});
  await guardar();
  await avisar(sesion, "abierto", sesion.video);
}

chrome.runtime.onMessage.addListener((mensaje, origen, responder) => {
  if (origen.id !== chrome.runtime.id || origen.frameId !== 0 || !origen.tab
      || !origen.documentId || !LOCAL.test(origen.url || "")) return;
  const {accion, video} = mensaje;
  enOrden(async () => {
    if (sesion && (origen.documentId !== sesion.documento || origen.tab.id !== sesion.local)) {
      return false;
    }
    if (accion === "detener") {
      await soltar();
      return true;
    }
    if (typeof video !== "string" || !/^[\w-]{11}$/.test(video)) return false;
    if (!sesion) {
      if (accion !== "abrir") return false;
      const tab = await chrome.tabs.create({url: enlace(video), active: true});
      sesion = {local: origen.tab.id, documento: origen.documentId, musica: tab.id,
                video, pendiente: video, fase: "ordenada"};
      await guardar();
      await avisar(sesion, "abierto", video);
    } else if (accion === "cambiar") {
      sesion.pendiente = video;
      await navegar();
    }
    return true;
  }).then(responder);
  return true;
});

// Never read external URLs, titles or content. Release the tab if another
// page starts loading unexpectedly, including after a manual reload.
chrome.tabs.onUpdated.addListener((id, cambio) => {
  if (!cambio.status && !cambio.discarded) return;
  enOrden(async () => {
    if (!sesion) return;
    if (id === sesion.local && (cambio.status === "loading" || cambio.discarded)) return soltar();
    if (id !== sesion.musica) return;
    if (cambio.discarded) return soltar();
    if (cambio.status === "loading") {
      if (sesion.fase !== "ordenada") return soltar();
      sesion.fase = "cargando";
      await guardar();
    } else if (cambio.status === "complete") {
      sesion.fase = "lista";
      await navegar();
    }
  });
});
function desvincular(id) {
  enOrden(() => {
    if (sesion && (id === sesion.local || id === sesion.musica)) return soltar();
  });
}
chrome.tabs.onRemoved.addListener(desvincular);
chrome.tabs.onReplaced.addListener((nuevo, anterior) => desvincular(anterior));
