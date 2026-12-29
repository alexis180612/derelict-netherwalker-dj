"use strict";
// All media comes from the YouTube IFrame player.
const $ = id => document.getElementById(id);
const cliente = Array.from(crypto.getRandomValues(new Uint8Array(12)), b => b.toString(16).padStart(2,"0")).join("");
const control = $("control");
let datos, reproductor, cargado, api, disponible = false, habilitado = false;
let conectado = false, actual = "", estado = "Ready to start", aviso = "", nivel = null;
let fase = "inactivo", animacion = 0, espera = 0, fallos = 0, bloqueado = false;
const instrucciones = "The video changes with the scene. Keep it visible beside the game or on another monitor.";

function render() {
    const pista = actual && cargado ? cargado : datos;
    const titulo = pista?.titulo || "Detecting scene…";
    $("titulo").textContent = titulo;
    $("titulo").classList.toggle("largo", titulo.length > 35);
    $("estado").textContent = estado;
    $("aviso").textContent = aviso || instrucciones;
    $("aviso").classList.toggle("alerta", Boolean(aviso));
    $("externo").hidden = !pista?.video;
    if (pista?.video) $("externo").href = "https://www.youtube.com/watch?v=" + pista.video;
    $("tipo").textContent = !conectado ? "Disconnected" : datos.demo ? "Demo" : "Live";
    $("escena").textContent = datos?.escena || "Waiting";
    const hp = datos?.vida;
    $("vida").textContent = hp == null ? "No signal" : hp + "%";
    $("barra").hidden = hp == null;
    $("barra").firstElementChild.style.width = (hp || 0) + "%";
    $("barra").firstElementChild.style.backgroundColor = hp <= 25 ? "#fd9b83" : "";
    if (datos) {
        const s = (datos.fundido / 2).toLocaleString("en", {maximumFractionDigits: 3});
        $("fundido").textContent = "Fade out " + s + " s   ·   Load video   ·   Fade in " + s + " s";
    }
    control.disabled = !conectado || !datos?.video;
    control.classList.toggle("pausa", habilitado);
    control.textContent = habilitado ? "Pause" : !api ? "Enable YouTube" :
        fase === "error" ? "Retry" : "Resume";
}

function mostrar(f, mensaje, detalle = "") {
    fase = f;
    estado = mensaje;
    aviso = detalle;
    render();
}

function visible() {
    if (document.hidden) return false;
    const r = $("medio").getBoundingClientRect();
    const w = Math.max(0, Math.min(r.right, innerWidth) - Math.max(0, r.left));
    const h = Math.max(0, Math.min(r.bottom, innerHeight) - Math.max(0, r.top));
    return r.width >= 200 && r.height >= 200 && w*h > 0.5*r.width*r.height;
}

function cancelar() {
    cancelAnimationFrame(animacion);
    clearTimeout(espera);
}

function parar(detalle = "", error = false) {
    cancelar();
    habilitado = false;
    actual = "";
    if (disponible) {
        reproductor.pauseVideo();
        if (nivel !== null) reproductor.setVolume(nivel);
    }
    mostrar(error ? "error" : "pausa", error ? "Unavailable" : "Paused", detalle);
}

function vigilar() {
    if (habilitado && !visible()) parar("Bring the video back into view and click Resume.");
}

function volumenInicial() {
    if (nivel === null) nivel = Math.round(datos.volumen * 100);
}

// Use a single visible player. Time each fade with a monotonic clock.
// Exclude the wait for the next PLAYING event from both fades.
function fundir(entrada, alFinal) {
    cancelar();
    const inicio = performance.now();
    const duracion = datos.fundido * 500;
    const desde = entrada ? 0 : nivel;
    const hasta = entrada ? nivel : 0;
    let previo = -1;
    mostrar(entrada ? "entrada" : "salida", entrada ? "Fading in" : "Fading out");
    function paso(t) {
        vigilar();
        if (!habilitado) return;
        const x = Math.min(1, Math.max(0, (t - inicio)/duracion));
        const v = Math.round(desde + (hasta-desde) * (1-Math.cos(Math.PI*x))/2);
        if (previo !== v) reproductor.setVolume(v);
        previo = v;
        if (x < 1) animacion = requestAnimationFrame(paso);
        else alFinal();
    }
    animacion = requestAnimationFrame(paso);
}

function cargarVideo(inicial = "") {
    vigilar();
    if (!habilitado || !disponible || !datos?.video) return;
    cancelar();
    volumenInicial();
    actual = "";
    cargado = datos;
    mostrar("cargando", "Loading video");
    reproductor.setVolume(0);
    espera = setTimeout(() => {
        if (fase === "cargando") parar("The video took too long to load. Check your connection and click Retry.", true);
    }, 30000);
    if (inicial === cargado.video) reproductor.playVideo();
    else reproductor.loadVideoById({videoId: cargado.video});
}

function conciliar() {
    if (!habilitado || !disponible || fase !== "sonando") return;
    const n = reproductor.getVolume();
    if (Number.isFinite(n)) nivel = n;
    if (cargado.video !== datos.video) {
        fundir(false, () => {
            // Keep the track playing if the scene changed back during the fade.
            if (datos.video === cargado.video) fundir(true, enReproduccion);
            else cargarVideo();
        });
    }
}

function enReproduccion() {
    mostrar("sonando", "Playing");
    conciliar();
}

function cambio(e) {
    if (!disponible) return;
    if (e.data === YT.PlayerState.PLAYING) {
        if (!conectado || !visible() || !cargado) {
            parar("Keep the video visible to continue.");
            return;
        }
        // YouTube’s Play button also resumes scene tracking.
        habilitado = true;
        actual = cargado.video;
        if (fase === "cargando") {
            clearTimeout(espera);
            fundir(true, enReproduccion);
        } else if (fase !== "entrada" && fase !== "salida") {
            enReproduccion();
        }
    } else if (e.data === YT.PlayerState.PAUSED && habilitado && fase !== "cargando") {
        cancelar();
        habilitado = false;
        actual = "";
        if (nivel !== null) reproductor.setVolume(nivel);
        mostrar("pausa", "Paused");
    } else if (e.data === YT.PlayerState.ENDED && habilitado && fase !== "cargando") {
        cargarVideo();
    } else if (e.data === YT.PlayerState.BUFFERING && fase === "sonando") {
        actual = "";
        mostrar("buffer", "Buffering");
    }
}

function errorVideo(e) {
    const problemas = {
        2: "Invalid video ID. Check youtube.json.",
        5: "Your browser could not play the HTML5 video.",
        100: "This video is no longer available.",
        101: "YouTube blocked embedded playback (101).",
        150: "YouTube blocked embedded playback (150).",
        153: "YouTube did not receive the page origin. Use the URL shown in the terminal."
    };
    parar((problemas[e.data] || "YouTube returned error " + e.data + ".") +
          " You can open the video directly on YouTube.", true);
    cargado = null;
}

function cargarAPI() {
    if (api) return api;
    api = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        const limite = setTimeout(() => reject(new Error("No response")), 18000);
        window.onYouTubeIframeAPIReady = () => { clearTimeout(limite); resolve(); };
        script.onerror = () => { clearTimeout(limite); reject(new Error("Network unavailable")); };
        script.src = "https://www.youtube.com/iframe_api";
        document.head.append(script);
    });
    return api;
}

async function activar() {
    if (habilitado) { parar(); return; }
    if (!datos?.video || !conectado) return;
    if (!visible()) {
        $("medio").scrollIntoView({block: "center"});
        if (!visible()) { mostrar("pausa", "Paused", "Enlarge the window to show the video."); return; }
    }
    habilitado = true;
    $("consentir").hidden = true;
    volumenInicial();
    if (disponible) {
        if (cargado?.video === datos.video && fase !== "error") {
            mostrar("reanudar", "Resuming");
            reproductor.setVolume(nivel);
            reproductor.playVideo();
        } else cargarVideo();
        return;
    }
    mostrar("api", "Connecting to YouTube");
    try {
        await cargarAPI();
        vigilar();
        if (!habilitado || reproductor) return;
        const marco = document.createElement("div");
        $("medio").replaceChildren(marco);
        const esperaAPI = setTimeout(() => {
            if (!disponible) {
                reproductor?.destroy();
                reproductor = null;
                parar("The player did not respond. Check your connection and browser permissions.", true);
            }
        }, 18000);
        const inicial = datos.video;
        reproductor = new YT.Player(marco, {
            width: "100%", height: "100%",
            videoId: inicial,
            playerVars: {origin: location.origin, playsinline: 1, autoplay: 0, controls: 1},
            events: {
                onReady: () => {
                    clearTimeout(esperaAPI);
                    disponible = true;
                    if (habilitado) cargarVideo(inicial);
                },
                onStateChange: cambio,
                onError: errorVideo,
                onAutoplayBlocked: () => parar("Your browser blocked autoplay. Click Resume or the Play button on the video.")
            }
        });
    } catch {
        api = null;
        parar("Could not connect to YouTube. Check your connection and try again.", true);
    }
}

async function sincronizar() {
    const abortar = new AbortController();
    const reloj = setTimeout(() => abortar.abort(), 1500);
    try {
        const resp = await fetch("estado", {
            method: "POST", headers: {"Content-Type": "application/json"},
            signal: abortar.signal, cache: "no-store",
            body: JSON.stringify({actual, estado, aviso, cliente})
        });
        if (resp.status === 409) {
            conectado = false;
            if (!bloqueado) parar("Another tab is connected. Close it to use this one.");
            bloqueado = true;
            return;
        }
        if (!resp.ok) throw new Error("Session ended");
        const nuevo = await resp.json();
        const cambio = !conectado || nuevo.video !== datos?.video ||
            nuevo.escena !== datos?.escena || nuevo.vida !== datos?.vida;
        if (!conectado) aviso = "";
        conectado = true;
        bloqueado = false;
        fallos = 0;
        datos = nuevo;
        if (cambio) render();
        vigilar();
        conciliar();
    } catch {
        fallos++;
        if (fallos >= 2) {
            conectado = false;
            parar("The session ended. Restart Derelict DJ from the terminal.");
        }
    } finally {
        clearTimeout(reloj);
        if (fallos < 5) setTimeout(sincronizar, bloqueado ? 1000 : 260);
    }
}

control.addEventListener("click", activar);
$("verPrivacidad").onclick = () => { $("privacidad").open = true; };
document.addEventListener("visibilitychange", vigilar);
window.addEventListener("resize", vigilar);
window.addEventListener("scroll", vigilar, {passive:true});
window.addEventListener("pagehide", () => parar());
sincronizar();
