/**
 * Asistente TECNOMOL — chatbot del visor GNN-Tox.
 *
 * Todo el frontend vive aquí; no depende de molecule.js ni de ningún otro
 * módulo del visor (solo lee el DOM de la página para dar contexto).
 *
 * ┌──────────────────────────────────────────────────────────────────────┐
 * │  CONTRATO CON EL BACKEND (las "firmas" para adaptar el FastAPI)      │
 * ├──────────────────────────────────────────────────────────────────────┤
 * │  POST /api/chat          (ver viz/routes/chat.py)                    │
 * │    Request  → ChatRequest   { messages, context, stream }            │
 * │    Response → ChatResponse  { reply, suggestions?, model? }          │
 * │               ó  text/event-stream (SSE) si stream = true:           │
 * │                  data: {"delta": "texto"}                            │
 * │                  data: {"suggestions": ["..."]}      (opcional)      │
 * │                  data: [DONE]                                        │
 * │  GET  /api/chat/status   (opcional) → { available, model?, detail? } │
 * │                                                                      │
 * │  Si POST /api/chat responde 404 / 405 / 501, el widget entra en      │
 * │  MODO DEMO (respuestas locales + insignia "Demo"). Cuando el         │
 * │  endpoint exista, el modo demo se desactiva solo.                    │
 * └──────────────────────────────────────────────────────────────────────┘
 *
 * La clave de la API del LLM va SIEMPRE en el backend (variable de entorno).
 * Nunca en este archivo ni en ninguna plantilla.
 *
 * Configuración opcional (definir ANTES de cargar este script):
 *   window.TECNOMOL_CHAT_CONFIG = { endpoint: "/api/chat", mode: "auto", stream: true };
 *   mode: "auto" (live y cae a demo si no hay backend) | "live" | "demo"
 */
(function () {
  "use strict";

  /* ======================================================================
   * 1. TIPOS (JSDoc) — espejo de los modelos Pydantic de viz/routes/chat.py
   * ====================================================================== */

  /**
   * @typedef {{ role: "user" | "assistant", content: string }} ChatMessage
   *
   * @typedef {{
   *   page: "home" | "analysis",
   *   smiles: string | null,
   *   compound_name: string | null,
   *   risk: string | null,                          // "BAJO" | "MODERADO" | "ALTO"
   *   predictions: Record<string, number> | null    // { "NR-AR": 0.12, ... } en [0, 1]
   * }} ChatContext
   *
   * @typedef {{ messages: ChatMessage[], context: ChatContext, stream: boolean }} ChatRequest
   *
   * @typedef {{
   *   name: string,
   *   family?: string,
   *   smiles: string,
   *   reason?: string,
   *   href: string,
   *   risk?: string | null,
   *   top_tasks?: Array<{task: string, probability?: number}> | null
   * }} MoleculeCard
   *
   * @typedef {{
   *   reply: string,
   *   suggestions?: string[],
   *   molecules?: MoleculeCard[],
   *   model?: string,
   *   demo?: boolean
   * }} ChatResponse
   */

  /* ======================================================================
   * 2. CONFIGURACIÓN
   * ====================================================================== */

  const DEFAULTS = {
    endpoint: "/api/chat",
    statusEndpoint: "/api/chat/status",
    mode: "auto",
    stream: true,
    maxHistory: 20, // mensajes que se envían al backend en cada petición
    maxStored: 40, // mensajes que se guardan en sessionStorage
    maxInputChars: 2000,
    requestTimeoutMs: 90000,
    storageKey: "gnntox-chat-v1",
  };
  const CFG = Object.assign({}, DEFAULTS, window.TECNOMOL_CHAT_CONFIG || {});

  const FOOT_NOTE =
    "Las respuestas son orientativas y pueden contener errores. No sustituyen una evaluación toxicológica oficial.";

  const SUGGEST_HOME = [
    "¿Qué significan las 12 dianas Tox21?",
    "¿Cómo leo el mapa de importancia XAI?",
    "¿Qué es un SMILES?",
    "¿Cómo se calcula el nivel de riesgo?",
  ];
  const SUGGEST_ANALYSIS = [
    "Explicame estas predicciones",
    "¿Qué átomos influyen más?",
    "¿Cómo se calcula el nivel de riesgo?",
    "¿Qué es un SMILES?",
  ];

  /* ======================================================================
   * 3. CONTEXTO DE LA PÁGINA (solo lectura del DOM)
   * ====================================================================== */

  /**
   * FIRMA: readContext() → ChatContext
   * Lee lo que el usuario está viendo para que el LLM pueda responder
   * sobre "esta molécula". En el inicio solo devuelve { page: "home" }.
   * @returns {ChatContext}
   */
  function readContext() {
    const ctx = { page: "home", smiles: null, compound_name: null, risk: null, predictions: null };
    const app = document.getElementById("molecule-app");
    if (!app) return ctx;

    ctx.page = "analysis";
    ctx.smiles = (app.dataset.smiles || "").trim() || null;

    const name = (document.getElementById("compound-name")?.textContent || "").trim();
    ctx.compound_name = name && name !== "Análisis de molécula" ? name : null;

    const badge = document.getElementById("risk-badge");
    if (badge && !badge.hidden) ctx.risk = (badge.textContent || "").trim() || null;

    const preds = {};
    document.querySelectorAll("#predictions-chart .pred-row").forEach((row) => {
      const task = row.dataset.task;
      const pct = parseFloat((row.querySelector(".pred-value")?.textContent || "").replace("%", ""));
      if (task && Number.isFinite(pct)) preds[task] = Math.round(pct) / 100;
    });
    if (Object.keys(preds).length) ctx.predictions = preds;

    return ctx;
  }

  /* ======================================================================
   * 4. CLIENTE DE API  ← AQUÍ SE CONECTA EL BACKEND
   * ====================================================================== */

  /**
   * FIRMA: chatSend(request, opts) → Promise<ChatResponse>
   *
   * Envía la conversación al backend (POST CFG.endpoint) y devuelve la
   * respuesta del LLM. Si el backend responde en streaming (SSE), llama a
   * `onToken(delta)` por cada fragmento y al final devuelve { reply } con el
   * texto completo.
   *
   * @param {ChatRequest} request
   * @param {{ signal?: AbortSignal, onToken?: (delta: string) => void }} [opts]
   * @returns {Promise<ChatResponse>}
   * @throws {Error} con mensaje legible para mostrar al usuario
   */
  async function chatSend(request, opts) {
    const { signal, onToken } = opts || {};

    if (CFG.mode === "demo") return demoSend(request, { signal, onToken });

    // Timeout propio + cancelación manual del usuario (botón "detener")
    const ctrl = new AbortController();
    const onAbort = () => ctrl.abort();
    signal?.addEventListener("abort", onAbort, { once: true });
    const timer = setTimeout(() => ctrl.abort(new DOMException("timeout", "TimeoutError")), CFG.requestTimeoutMs);

    try {
      let res;
      try {
        res = await fetch(CFG.endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "text/event-stream, application/json" },
          body: JSON.stringify(request),
          signal: ctrl.signal,
        });
      } catch (err) {
        if (signal?.aborted) throw err; // cancelado por el usuario
        if (err && err.name === "TimeoutError") throw new Error("El asistente tardó demasiado en responder. Probá de nuevo.");
        if (ctrl.signal.aborted) throw new Error("El asistente tardó demasiado en responder. Probá de nuevo.");
        throw new Error("No se pudo conectar con el asistente. Revisá tu conexión e intentá de nuevo.");
      }

      clearTimeout(timer); // el timeout cubre hasta recibir cabeceras; el streaming puede durar más

      // Endpoint aún no implementado → modo demo (solo en "auto")
      if (CFG.mode === "auto" && [404, 405, 501].includes(res.status)) {
        return demoSend(request, { signal, onToken });
      }

      if (!res.ok) throw new Error(await readError(res));

      const type = (res.headers.get("content-type") || "").toLowerCase();
      return type.includes("text/event-stream") ? await readSSE(res, onToken) : await readJSON(res, onToken);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    }
  }

  /** FIRMA: probeStatus() → Promise<boolean>   (¿hay LLM conectado?) */
  async function probeStatus() {
    if (CFG.mode === "demo") return false;
    try {
      const res = await fetch(CFG.statusEndpoint, { headers: { Accept: "application/json" } });
      if (!res.ok) return false;
      const data = await res.json();
      return Boolean(data && data.available);
    } catch (_) {
      return false;
    }
  }

  async function readError(res) {
    let detail = "";
    try {
      const data = await res.json();
      detail = typeof data?.detail === "string" ? data.detail : data?.error || "";
    } catch (_) {}
    if (res.status === 429) return detail || "Demasiadas consultas seguidas. Esperá un momento e intentá de nuevo.";
    return detail || `El asistente no pudo responder (error ${res.status}).`;
  }

  async function readJSON(res, onToken) {
    const data = await res.json();
    const reply = String(data?.reply ?? "");
    if (!reply) throw new Error("El asistente devolvió una respuesta vacía.");
    onToken?.(reply);
    return {
      reply,
      suggestions: Array.isArray(data.suggestions) ? data.suggestions.slice(0, 4) : [],
      molecules: normalizeMolecules(data.molecules),
      model: data.model,
    };
  }

  /** @param {unknown} raw @returns {MoleculeCard[]} */
  function normalizeMolecules(raw) {
    if (!Array.isArray(raw)) return [];
    return raw
      .filter((m) => m && typeof m === "object" && typeof m.href === "string" && m.href.startsWith("/analyze"))
      .slice(0, 4)
      .map((m) => ({
        name: String(m.name || "Compuesto"),
        family: String(m.family || ""),
        smiles: String(m.smiles || ""),
        reason: String(m.reason || ""),
        href: String(m.href),
        risk: m.risk ? String(m.risk) : null,
        top_tasks: Array.isArray(m.top_tasks) ? m.top_tasks : null,
      }));
  }

  async function readSSE(res, onToken) {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let reply = "";
    let suggestions = [];
    let molecules = [];
    let done = false;

    function handle(block) {
      const data = block
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).replace(/^ /, ""))
        .join("\n");
      if (!data) return;
      if (data.trim() === "[DONE]") {
        done = true;
        return;
      }
      let obj = null;
      try {
        obj = JSON.parse(data);
      } catch (_) {}
      if (obj && typeof obj === "object") {
        if (obj.error) throw new Error(String(obj.error));
        if (Array.isArray(obj.suggestions)) suggestions = obj.suggestions.slice(0, 4);
        if (Array.isArray(obj.molecules)) molecules = normalizeMolecules(obj.molecules);
        const delta = obj.delta ?? obj.token ?? obj.text ?? obj.content;
        if (typeof delta === "string" && delta) {
          reply += delta;
          onToken?.(delta);
        }
      } else {
        reply += data; // texto plano
        onToken?.(data);
      }
    }

    while (!done) {
      const { value, done: finished } = await reader.read();
      if (finished) break;
      buf += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let idx;
      while ((idx = buf.indexOf("\n\n")) !== -1) {
        handle(buf.slice(0, idx));
        buf = buf.slice(idx + 2);
      }
    }
    if (buf.trim()) handle(buf);
    if (!reply) throw new Error("El asistente devolvió una respuesta vacía.");
    return { reply, suggestions, molecules };
  }

  /* ======================================================================
   * 5. MODO DEMO (solo mientras el backend no exista)
   *    Respuestas locales sobre el propio visor; nada de datos inventados.
   * ====================================================================== */

  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  function plain(s) {
    return String(s).toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  }

  function demoAnswer(question, ctx) {
    const q = plain(question);

    if (/diana|tox21|ensayo/.test(q)) {
      return (
        "El modelo estima **12 ensayos del benchmark Tox21**:\n" +
        "- **Receptores nucleares (7):** NR-AR, NR-AR-LBD, NR-AhR, NR-Aromatase, NR-ER, NR-ER-LBD y NR-PPAR-gamma.\n" +
        "- **Respuesta al estrés (5):** SR-ARE, SR-AtAD5, SR-HSE, SR-MMP y SR-p53.\n\n" +
        "Cada barra del visor es la probabilidad de que el compuesto sea activo en esa diana."
      );
    }
    if (/riesgo|nivel|moderado/.test(q)) {
      return (
        "El nivel de riesgo sale de la **probabilidad más alta** entre las 12 dianas: " +
        "**ALTO** si supera 70 %, **MODERADO** entre 40 % y 70 %, y **BAJO** si es menor a 40 %. " +
        "Es una guía de priorización, no un veredicto toxicológico."
      );
    }
    if (ctx && ctx.page === "analysis" && /predic|resultado|esta molecula|este compuesto/.test(q) && ctx.predictions) {
      const top = Object.entries(ctx.predictions)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([t, p]) => `**${t}** (${Math.round(p * 100)} %)`)
        .join(", ");
      const who = ctx.compound_name ? `Para **${ctx.compound_name}**` : "Para esta molécula";
      const risk = ctx.risk ? ` El nivel de riesgo es **${ctx.risk}**.` : "";
      return `${who}, las dianas con mayor probabilidad son ${top}.${risk}\n\nCuando el asistente esté conectado al modelo de lenguaje podré interpretar estos valores en detalle.`;
    }
    if (/explicaci|xai|importan|grad|atomo|color|mapa|influy/.test(q)) {
      return (
        "Las explicaciones **XAI** (Grad-CAM y GNNExplainer) asignan a cada átomo una importancia de 0 a 1 " +
        "para la diana elegida. En el 2D y en el 3D se usa la misma paleta amarillo-rojo: " +
        "cuanto más rojo, más pesó ese átomo en la predicción."
      );
    }
    if (/smiles/.test(q)) {
      return (
        "Un **SMILES** es una línea de texto que describe una molécula. Por ejemplo, " +
        "`CCOP(=S)(OCC)Oc1nc(Cl)c(Cl)cc1Cl` es el clorpirifos. " +
        "Podés pegarlo en la pestaña *Analizar SMILES* o dibujar la estructura."
      );
    }
    if (/modelo|gin|gnn|red neuronal|auc|precision|entren/.test(q)) {
      return (
        "El núcleo es una **red neuronal de grafos tipo GIN** (4 capas) que ve cada molécula como un grafo de átomos y enlaces. " +
        "Se entrenó con Tox21 usando un split por scaffold, y logra un AUC-ROC medio de unos 0.76 en test."
      );
    }
    return (
      "Estoy en **modo demostración**: todavía no estoy conectado al modelo de lenguaje, " +
      "así que solo puedo responder preguntas básicas sobre el visor (dianas Tox21, XAI, SMILES y nivel de riesgo)."
    );
  }

  /** @returns {Promise<ChatResponse>} */
  async function demoSend(request, opts) {
    const { signal, onToken } = opts || {};
    const last = [...request.messages].reverse().find((m) => m.role === "user");
    const text = demoAnswer(last ? last.content : "", request.context);

    await wait(450);
    const parts = text.match(/\S+\s*/g) || [text];
    for (let i = 0; i < parts.length; i += 3) {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      onToken?.(parts.slice(i, i + 3).join(""));
      await wait(28);
    }
    return {
      reply: text,
      suggestions: request.context.page === "analysis" ? SUGGEST_ANALYSIS.slice(1) : SUGGEST_HOME.slice(0, 3),
      demo: true,
    };
  }

  /* ======================================================================
   * 6. TEXTO SEGURO (markdown mínimo, sin innerHTML con contenido crudo)
   * ====================================================================== */

  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  /** Renderiza TeX con KaTeX; si falta la lib o falla, deja el código escapado. */
  function renderKatex(tex, displayMode) {
    const clean = String(tex || "").trim();
    if (!clean) return "";
    if (typeof katex === "undefined" || !katex.renderToString) {
      return escapeHtml(displayMode ? `$$${clean}$$` : `$${clean}$`);
    }
    try {
      return katex.renderToString(clean, {
        throwOnError: false,
        displayMode: !!displayMode,
        output: "html",
        trust: false,
      });
    } catch (_) {
      return escapeHtml(displayMode ? `$$${clean}$$` : `$${clean}$`);
    }
  }

  /**
   * Extrae $...$ / $$...$$ antes del escape HTML y deja placeholders.
   * shortcut: no parsea \\(...\\) ni \\[...\\]; ampliar si el modelo los usa.
   */
  function extractMath(text) {
    const slots = [];
    const mark = (html) => {
      const i = slots.length;
      slots.push(html);
      return `⟦M${i}⟧`;
    };
    let raw = String(text).replace(/\r\n?/g, "\n");
    // No tocar math dentro de fences ```...```
    const parts = raw.split(/(```[\s\S]*?```)/g);
    raw = parts
      .map((part) => {
        if (part.startsWith("```")) return part;
        return part
          .replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => mark(renderKatex(tex, true)))
          .replace(/\$([^$\n]+?)\$/g, (_, tex) => mark(renderKatex(tex, false)));
      })
      .join("");
    return { text: raw, slots };
  }

  function restoreMath(html, slots) {
    return String(html).replace(/⟦M(\d+)⟧/g, (_, i) => slots[Number(i)] || "");
  }

  // `s` ya viene escapado. Código en línea primero, para no formatear dentro de él.
  function inlineMd(s) {
    return s
      .split(/(`[^`]+`)/g)
      .map((seg, i) => {
        if (i % 2 === 1) return `<code>${seg.slice(1, -1)}</code>`;
        return seg
          .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
          .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
      })
      .join("");
  }

  function renderMarkdown(text) {
    const { text: withMarks, slots } = extractMath(text);
    const lines = escapeHtml(withMarks).split("\n");
    let html = "";
    let para = [];
    let list = null; // "ul" | "ol"
    let code = null; // array de líneas mientras hay un bloque ```

    const flushPara = () => {
      if (para.length) html += `<p>${para.map(inlineMd).join("<br>")}</p>`;
      para = [];
    };
    const flushList = () => {
      if (list) html += `</${list}>`;
      list = null;
    };

    for (const line of lines) {
      if (/^\s*```/.test(line)) {
        if (code === null) {
          flushPara();
          flushList();
          code = [];
        } else {
          html += `<pre><code>${code.join("\n")}</code></pre>`;
          code = null;
        }
        continue;
      }
      if (code !== null) {
        code.push(line);
        continue;
      }
      let m;
      if ((m = line.match(/^\s*[-*•]\s+(.*)$/))) {
        flushPara();
        if (list !== "ul") {
          flushList();
          html += "<ul>";
          list = "ul";
        }
        html += `<li>${inlineMd(m[1])}</li>`;
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
        flushPara();
        if (list !== "ol") {
          flushList();
          html += "<ol>";
          list = "ol";
        }
        html += `<li>${inlineMd(m[1])}</li>`;
      } else if ((m = line.match(/^#{1,4}\s+(.*)$/))) {
        flushPara();
        flushList();
        html += `<p><strong>${inlineMd(m[1])}</strong></p>`;
      } else if (!line.trim()) {
        flushPara();
        flushList();
      } else {
        flushList();
        para.push(line);
      }
    }
    if (code !== null) html += `<pre><code>${code.join("\n")}</code></pre>`; // bloque sin cerrar (streaming)
    flushPara();
    flushList();
    return restoreMath(html, slots);
  }

  /* ======================================================================
   * 7. ESTADO + PERSISTENCIA (sessionStorage: sobrevive al cambiar de página)
   * ====================================================================== */

  /** @type {{messages: ChatMessage[], busy: boolean, demo: boolean, controller: AbortController|null}} */
  const state = { messages: [], busy: false, demo: false, controller: null };

  function loadHistory() {
    try {
      const raw = sessionStorage.getItem(CFG.storageKey);
      const data = raw ? JSON.parse(raw) : null;
      if (data && Array.isArray(data.messages)) {
        state.messages = data.messages
          .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
          .slice(-CFG.maxStored);
      }
    } catch (_) {}
  }

  function saveHistory() {
    try {
      sessionStorage.setItem(CFG.storageKey, JSON.stringify({ v: 1, messages: state.messages.slice(-CFG.maxStored) }));
    } catch (_) {}
  }

  /* ======================================================================
   * 8. INTERFAZ
   * ====================================================================== */

  let els = null; // referencias del panel
  let drawer = null; // { root, backdrop, fab } (solo modo drawer)
  let navBtn = null;
  let lastFocus = null;

  function buildPanel() {
    const root = document.createElement("div");
    root.className = "chat-panel";
    root.innerHTML = `
      <div class="chat-head">
        <span class="chat-avatar" aria-hidden="true"><i data-lucide="sparkles"></i></span>
        <div class="chat-head-text">
          <h2 class="zone-title" id="chat-title">Asistente TECNOMOL</h2>
          <p class="chat-sub">Preguntá sobre toxicidad, dianas Tox21 y explicaciones XAI.</p>
        </div>
        <span class="chat-badge" data-ref="badge" hidden title="El asistente aún no está conectado al modelo de lenguaje">Demo</span>
        <button type="button" class="chat-icon-btn" data-ref="clear" aria-label="Nueva conversación" title="Nueva conversación">
          <i data-lucide="rotate-ccw" aria-hidden="true"></i>
        </button>
        <button type="button" class="chat-icon-btn chat-drawer-only" data-ref="close" aria-label="Cerrar asistente" title="Cerrar">
          <i data-lucide="x" aria-hidden="true"></i>
        </button>
      </div>
      <div class="chat-log" data-ref="log" role="log" aria-live="polite" aria-relevant="additions text" aria-label="Conversación" tabindex="0"></div>
      <div class="chat-suggest" data-ref="suggest"></div>
      <form class="chat-form" data-ref="form" autocomplete="off">
        <textarea data-ref="input" rows="1" maxlength="${CFG.maxInputChars}" placeholder="Escribí tu pregunta…" aria-label="Mensaje para el asistente"></textarea>
        <button type="submit" class="btn btn-primary chat-send" data-ref="send" data-state="idle" aria-label="Enviar mensaje" title="Enviar">
          <i data-lucide="arrow-up" class="ico-send" aria-hidden="true"></i>
          <i data-lucide="square" class="ico-stop" aria-hidden="true"></i>
        </button>
      </form>
      <p class="chat-foot">${FOOT_NOTE}</p>
    `;
    const ref = (n) => root.querySelector(`[data-ref="${n}"]`);
    els = {
      root,
      badge: ref("badge"),
      clear: ref("clear"),
      close: ref("close"),
      log: ref("log"),
      suggest: ref("suggest"),
      form: ref("form"),
      input: ref("input"),
      send: ref("send"),
    };
    return root;
  }

  function icons() {
    if (window.lucide) {
      try {
        lucide.createIcons();
      } catch (_) {}
    }
  }

  function nearBottom() {
    return els.log.scrollHeight - els.log.scrollTop - els.log.clientHeight < 90;
  }
  function scrollEnd(force) {
    if (force || nearBottom()) els.log.scrollTop = els.log.scrollHeight;
  }

  function bubble(role, content) {
    const div = document.createElement("div");
    div.className = `chat-msg chat-msg-${role}`;
    if (content) div.innerHTML = renderMarkdown(content);
    els.log.appendChild(div);
    return div;
  }

  /**
   * Tarjetas clicables → /analyze (el href lo arma el backend).
   * @param {HTMLElement} node
   * @param {MoleculeCard[]} cards
   */
  function appendMoleculeCards(node, cards) {
    const list = normalizeMolecules(cards);
    if (!list.length) return;
    let wrap = node.querySelector(".chat-mol-cards");
    if (!wrap) {
      wrap = document.createElement("div");
      wrap.className = "chat-mol-cards";
      node.appendChild(wrap);
    } else {
      wrap.innerHTML = "";
    }
    list.forEach((card) => {
      const a = document.createElement("a");
      a.className = "chat-mol-card";
      a.href = card.href;
      a.rel = "noopener";

      const title = document.createElement("span");
      title.className = "chat-mol-title";
      title.textContent = card.name;

      const meta = document.createElement("span");
      meta.className = "chat-mol-meta";
      const bits = [];
      if (card.family) bits.push(card.family);
      if (card.risk) bits.push(`Riesgo ${card.risk}`);
      meta.textContent = bits.join(" · ");

      const reason = document.createElement("span");
      reason.className = "chat-mol-reason";
      reason.textContent = card.reason || "";

      const cta = document.createElement("span");
      cta.className = "chat-mol-cta";
      cta.textContent = "Ver análisis →";

      a.append(title, meta, reason, cta);
      wrap.appendChild(a);
    });
    icons();
  }

  function typingDots(node) {
    node.innerHTML = '<span class="chat-typing" aria-label="El asistente está escribiendo"><i></i><i></i><i></i></span>';
  }

  function welcomeText() {
    return readContext().page === "analysis"
      ? "¡Hola! Soy el asistente de TECNOMOL. Puedo explicarte estas predicciones, el mapa XAI o proponerte moléculas relacionadas para analizar. ¿Qué querés saber?"
      : "¡Hola! Soy el asistente de TECNOMOL. Contame tu caso (cultivo, plaga o familia química) y te propongo moléculas para analizar, o preguntame por dianas Tox21 y XAI.";
  }

  function defaultSuggestions() {
    return readContext().page === "analysis" ? SUGGEST_ANALYSIS : SUGGEST_HOME;
  }

  function setSuggestions(list) {
    els.suggest.innerHTML = "";
    (list || []).slice(0, 4).forEach((text) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chat-chip";
      b.textContent = text;
      b.addEventListener("click", () => send(text));
      els.suggest.appendChild(b);
    });
  }

  function renderAll() {
    els.log.innerHTML = "";
    if (!state.messages.length) {
      bubble("assistant", welcomeText());
      setSuggestions(defaultSuggestions());
    } else {
      bubble("assistant", welcomeText());
      state.messages.forEach((m) => bubble(m.role, m.content));
      setSuggestions([]);
    }
    scrollEnd(true);
  }

  function updateBadge() {
    els.badge.hidden = !state.demo;
  }

  function setBusy(busy) {
    state.busy = busy;
    els.send.dataset.state = busy ? "busy" : "idle";
    els.send.setAttribute("aria-label", busy ? "Detener respuesta" : "Enviar mensaje");
    els.send.title = busy ? "Detener" : "Enviar";
  }

  function autoGrow() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 128) + "px";
  }

  /** @returns {ChatRequest} */
  function buildRequest() {
    return {
      messages: state.messages.slice(-CFG.maxHistory).map((m) => ({ role: m.role, content: m.content })),
      context: readContext(),
      stream: Boolean(CFG.stream),
    };
  }

  async function send(text) {
    text = String(text || "").trim();
    if (!text || state.busy) return;

    els.input.value = "";
    autoGrow();
    setSuggestions([]);

    state.messages.push({ role: "user", content: text });
    saveHistory();
    bubble("user", text);
    scrollEnd(true);
    await ask();
  }

  async function ask() {
    setBusy(true);
    const node = bubble("assistant", "");
    typingDots(node);
    scrollEnd(true);

    state.controller = new AbortController();
    let acc = "";

    try {
      const res = await chatSend(buildRequest(), {
        signal: state.controller.signal,
        onToken: (delta) => {
          const stick = nearBottom();
          acc += delta;
          node.innerHTML = renderMarkdown(acc);
          if (stick) scrollEnd(true);
        },
      });

      const reply = res.reply || acc;
      node.innerHTML = renderMarkdown(reply);
      appendMoleculeCards(node, res.molecules || []);
      state.messages.push({ role: "assistant", content: reply });
      saveHistory();
      state.demo = Boolean(res.demo);
      updateBadge();
      setSuggestions(res.suggestions || []);
    } catch (err) {
      if (err && err.name === "AbortError") {
        // El usuario detuvo la respuesta: conservar lo que alcanzó a llegar
        if (acc.trim()) {
          state.messages.push({ role: "assistant", content: acc });
          saveHistory();
        } else {
          node.remove();
        }
      } else {
        showError(node, (err && err.message) || "El asistente no pudo responder.");
      }
    } finally {
      state.controller = null;
      setBusy(false);
      scrollEnd(true);
    }
  }

  function showError(node, message) {
    node.className = "chat-msg chat-msg-error";
    node.innerHTML = "";
    const p = document.createElement("p");
    p.textContent = message;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "chat-retry";
    retry.textContent = "Reintentar";
    retry.addEventListener("click", () => {
      if (state.busy) return;
      node.remove();
      ask();
    });
    node.append(p, retry);
  }

  function clearChat() {
    state.controller?.abort();
    state.messages = [];
    saveHistory();
    renderAll();
    els.input.focus({ preventScroll: true });
  }

  function bindPanel() {
    els.form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (state.busy) {
        state.controller?.abort();
        return;
      }
      send(els.input.value);
    });
    els.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        if (!state.busy) send(els.input.value);
      }
    });
    els.input.addEventListener("input", autoGrow);
    els.clear.addEventListener("click", clearChat);
  }

  /* ---- panel lateral ---- */

  function isOpen() {
    return Boolean(drawer && drawer.root.classList.contains("open"));
  }

  function openDrawer() {
    if (!drawer || isOpen()) return;
    lastFocus = document.activeElement;
    drawer.root.classList.add("open");
    drawer.backdrop.classList.add("open");
    document.body.classList.add("chat-open");
    navBtn?.setAttribute("aria-expanded", "true");
    renderContextRefresh();
    setTimeout(() => els.input.focus({ preventScroll: true }), 60);
  }

  function closeDrawer() {
    if (!drawer || !isOpen()) return;
    drawer.root.classList.remove("open");
    drawer.backdrop.classList.remove("open");
    document.body.classList.remove("chat-open");
    navBtn?.setAttribute("aria-expanded", "false");
    (lastFocus && document.contains(lastFocus) ? lastFocus : navBtn || drawer.fab)?.focus?.({ preventScroll: true });
  }

  // El saludo depende de la página; si no hay mensajes, refrescarlo al abrir.
  function renderContextRefresh() {
    if (!state.messages.length && !state.busy) renderAll();
  }

  function trapFocus(e) {
    if (e.key !== "Tab" || !isOpen()) return;
    const focusables = [...drawer.root.querySelectorAll("button, textarea, a[href]")].filter(
      (n) => !n.disabled && n.offsetParent !== null
    );
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  /* ======================================================================
   * 9. ARRANQUE
   * ====================================================================== */

  function mount() {
    const inline = document.getElementById("chat-inline-mount");
    navBtn = document.getElementById("chatNavBtn");

    loadHistory();
    const panel = buildPanel();

    if (inline) {
      // Modo inline: la tarjeta del inicio
      inline.appendChild(panel);
      inline.hidden = false;
      navBtn?.addEventListener("click", () => {
        inline.scrollIntoView({ behavior: "smooth", block: "center" });
        setTimeout(() => els.input.focus({ preventScroll: true }), 350);
      });
    } else {
      // Modo drawer: panel lateral + botón flotante
      const root = document.createElement("aside");
      root.className = "chat-drawer";
      root.setAttribute("role", "dialog");
      root.setAttribute("aria-modal", "true");
      root.setAttribute("aria-labelledby", "chat-title");
      root.appendChild(panel);

      const backdrop = document.createElement("div");
      backdrop.className = "chat-backdrop";
      backdrop.addEventListener("click", closeDrawer);

      const fab = document.createElement("button");
      fab.type = "button";
      fab.className = "btn chat-fab";
      fab.setAttribute("aria-label", "Abrir asistente TECNOMOL");
      fab.title = "Asistente TECNOMOL";
      fab.innerHTML = '<i data-lucide="sparkles" aria-hidden="true"></i>';
      fab.addEventListener("click", openDrawer);

      document.body.append(backdrop, root, fab);
      drawer = { root, backdrop, fab };

      els.close.addEventListener("click", closeDrawer);
      navBtn?.addEventListener("click", () => (isOpen() ? closeDrawer() : openDrawer()));
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && isOpen()) closeDrawer();
        trapFocus(e);
      });
    }

    bindPanel();
    renderAll();
    icons();

    // Si KaTeX llega tarde (CDN), re-pintar el historial para fórmulas ya guardadas.
    if (typeof katex === "undefined") {
      let tries = 0;
      const wait = setInterval(() => {
        if (typeof katex !== "undefined") {
          clearInterval(wait);
          renderAll();
        } else if (++tries > 50) {
          clearInterval(wait);
        }
      }, 100);
    }

    // ¿Hay un LLM conectado? Solo informa la insignia "Demo"; no bloquea nada.
    if (CFG.mode === "demo") {
      state.demo = true;
      updateBadge();
    } else if (CFG.mode === "auto") {
      probeStatus().then((ok) => {
        if (!ok && !state.messages.some((m) => m.role === "assistant")) {
          state.demo = true;
          updateBadge();
        }
      });
    }

    window.TecnomolChat = {
      config: CFG,
      open: () => (drawer ? openDrawer() : els.input.focus()),
      close: closeDrawer,
      send,
      clear: clearChat,
      readContext,
    };
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();