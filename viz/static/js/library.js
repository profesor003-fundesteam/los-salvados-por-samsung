/**
 * Biblioteca del visor: filtros por familia y preview 3D perezoso.
 */
document.addEventListener("DOMContentLoaded", () => {
    const root = document.getElementById("library-by-family");
    const countEl = document.getElementById("library-count");
    const textInput = document.getElementById("filter-text");
    const tags = [...document.querySelectorAll("#tag-bar .filter-tag")];
    if (!root) return;

    const total = root.querySelectorAll(".corpus-card").length;

    function selectedFamilies() {
        return tags
            .filter((tag) => tag.getAttribute("aria-pressed") === "true")
            .map((tag) => tag.dataset.family);
    }

    function applyFilters() {
        const families = selectedFamilies();
        const text = (textInput?.value || "").trim().toLowerCase();
        let visible = 0;

        root.querySelectorAll(".corpus-family-block").forEach((block) => {
            const blockFamily = block.dataset.family || "";
            let shown = 0;
            block.querySelectorAll(".corpus-card").forEach((card) => {
                const familyOk = !families.length || families.includes(card.dataset.family);
                const haystack = `${card.dataset.name || ""} ${card.dataset.formula || ""}`;
                const textOk = !text || haystack.includes(text);
                const on = familyOk && textOk;
                card.style.display = on ? "" : "none";
                if (on) shown += 1;
            });
            const familyOk = !families.length || families.includes(blockFamily);
            block.hidden = !familyOk || shown === 0;
            visible += shown;
            if (shown && (text || families.length)) block.open = true;
        });

        if (countEl) countEl.textContent = String(text || families.length ? visible : total);
        mountVisible();
    }

    tags.forEach((tag) => {
        tag.addEventListener("click", () => {
            const on = tag.getAttribute("aria-pressed") === "true";
            tag.setAttribute("aria-pressed", on ? "false" : "true");
            tag.classList.toggle("on", !on);
            applyFilters();
        });
    });

    textInput?.addEventListener("input", applyFilters);

    document.getElementById("btn-expand-all")?.addEventListener("click", () => {
        root.querySelectorAll(".corpus-family-block").forEach((block) => {
            if (!block.hidden) block.open = true;
        });
        mountVisible();
    });
    document.getElementById("btn-collapse-all")?.addEventListener("click", () => {
        root.querySelectorAll(".corpus-family-block").forEach((block) => {
            block.open = false;
        });
    });

    root.querySelectorAll(".corpus-family-block").forEach((block) => {
        block.addEventListener("toggle", () => {
            if (block.open) mountVisible();
        });
    });

    function viewerBg() {
        const theme = document.documentElement.getAttribute("data-theme");
        return theme === "dark" ? "#0a0e14" : "#E8EEF5";
    }

    function mountPreview(el) {
        if (el.dataset.mounted === "1") return;
        const smiles = el.dataset.smiles || "";
        const lib = window.$3Dmol || window["3Dmol"];
        if (!smiles || !lib || typeof lib.createViewer !== "function") {
            el.innerHTML = '<span class="corpus-mol-loading">3D no disponible</span>';
            el.dataset.mounted = "1";
            return;
        }
        el.dataset.mounted = "1";
        fetch(`/api/mol3d?smiles=${encodeURIComponent(smiles)}`)
            .then(async (res) => {
                const data = await res.json().catch(() => ({}));
                if (!res.ok) throw new Error(data.detail || "sin 3D");
                return data;
            })
            .then((data) => {
                const structure = data.sdf || data.mol_block;
                const format = data.sdf ? "sdf" : "mol";
                if (!structure) throw new Error("sin estructura");
                el.innerHTML = "";
                el.classList.add("ready");
                const bg = viewerBg();
                el.style.backgroundColor = bg;
                const viewer = lib.createViewer(el, {
                    backgroundColor: bg,
                    antialias: true,
                    disableFog: true,
                });
                viewer.addModel(structure, format);
                viewer.setStyle({}, { stick: { radius: 0.14 }, sphere: { scale: 0.22 } });
                viewer.zoomTo();
                viewer.render();
            })
            .catch(() => {
                el.innerHTML = '<span class="corpus-mol-loading">Sin preview</span>';
            });
    }

    function mountVisible() {
        const blocks = [...root.querySelectorAll(".corpus-family-block")];
        blocks.forEach((block) => {
            if (!block.open || block.hidden) return;
            block.querySelectorAll(".corpus-mol-preview:not([data-mounted='1'])").forEach((el) => {
                const card = el.closest(".corpus-card");
                if (card && card.style.display === "none") return;
                const rect = el.getBoundingClientRect();
                const near = rect.top < window.innerHeight + 240 && rect.bottom > -80;
                if (near) mountPreview(el);
            });
        });
    }

    window.addEventListener("scroll", mountVisible, { passive: true });
    applyFilters();
});
