/**
 * Editor de dibujo molecular (JSME) → analizar con el modelo GIN.
 *
 * La librería JSME se sirve localmente desde /static/vendor/jsme/ (offline).
 * Si no está presente, se muestra un fallback con instrucciones y el usuario
 * puede seguir usando "Buscar por nombre" o "Analizar SMILES".
 */
(function () {
    const container = document.getElementById("jsme-container");
    const fallback = document.getElementById("jsme-fallback");
    const btn = document.getElementById("btn-analyze-draw");
    const note = document.getElementById("draw-note");
    if (!container) return;

    let applet = null;

    function showFallback() {
        if (fallback) {
            fallback.hidden = false;
            fallback.innerHTML =
                "Editor de dibujo no disponible. Colocá la librería <code>JSME</code> en " +
                "<code>viz/static/vendor/jsme/</code> (archivo <code>jsme.nocache.js</code>) para habilitar el dibujo. " +
                "Mientras tanto, usá <strong>Buscar por nombre</strong> o <strong>Analizar SMILES</strong>.";
        }
        if (note) note.textContent = "Editor no cargado — ver instrucciones.";
        if (btn) btn.disabled = true;
    }

    function init() {
        try {
            applet = new JSApplet.JSME("jsme-container", "100%", "340px", {
                options: "oldlook,star",
            });
            if (btn) btn.disabled = false;
            if (note) note.textContent = "Dibujá una estructura y analizala con el modelo GIN.";
            window.__jsmeGetSmiles = () => {
                try { return applet ? applet.smiles() : ""; } catch (_) { return ""; }
            };
        } catch (e) {
            showFallback();
        }
    }

    // JSME invoca jsmeOnLoad() cuando termina de cargar
    window.jsmeOnLoad = init;

    // Si la librería no está (404 → __jsmeMissing) o no cargó a tiempo → fallback
    setTimeout(() => {
        if (!applet && (window.__jsmeMissing || typeof JSApplet === "undefined")) {
            showFallback();
        }
    }, 4000);

    btn?.addEventListener("click", () => {
        const smi = (window.__jsmeGetSmiles ? window.__jsmeGetSmiles() : "").trim();
        if (!smi) {
            if (window.GnnToxToast?.showToast) {
                window.GnnToxToast.showToast("Dibujá una estructura válida primero.", "warn", 4000);
            }
            return;
        }
        window.location.href =
            "/analyze?smiles=" + encodeURIComponent(smi) + "&name=" + encodeURIComponent("Dibujo");
    });
})();
