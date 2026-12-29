// Runs only when the user clicks the extension on the local dashboard.
(() => {
  if (window !== top || !/^http:\/\/localhost:[1-9]\d{0,4}\/[\w-]{32}\/$/.test(location.href)
      || !document.querySelector('meta[name="derelict-enlaces"][content="1"]')) return;
  const destino = document.getElementById("destino");
  if (!destino || globalThis.derelictVinculado) return;
  globalThis.derelictVinculado = true;

  let ultimo = "";
  const observador = new MutationObserver(leer);
  function informar(estado, video = "") {
    if (!globalThis.derelictVinculado) return;
    if (estado !== "abierto") {
      observador.disconnect();
      chrome.runtime.onMessage.removeListener(recibir);
      globalThis.derelictVinculado = false;
    }
    document.dispatchEvent(new CustomEvent("derelict-enlace", {
      bubbles: true, detail: {estado, video}
    }));
  }
  function recibir(mensaje, origen, responder) {
    if (origen.id !== chrome.runtime.id || !mensaje.estado) return;
    responder(true);
    informar(mensaje.estado, mensaje.video);
  }
  function enviar(accion, video) {
    chrome.runtime.sendMessage({accion, video})
      .then(ok => { if (!ok) informar("error"); })
      .catch(() => informar("error"));
  }
  function leer() {
    const {activo, video} = destino.dataset;
    if (activo !== "1") {
      observador.disconnect();
      if (ultimo) enviar("detener", "");
      else informar("cerrado");
      return;
    }
    if (!/^[\w-]{11}$/.test(video || "") || video === ultimo) return;
    enviar(ultimo ? "cambiar" : "abrir", video);
    ultimo = video;
  }
  chrome.runtime.onMessage.addListener(recibir);
  observador.observe(destino, {attributes: true, attributeFilter: ["data-video", "data-activo"]});
  leer();
})();
