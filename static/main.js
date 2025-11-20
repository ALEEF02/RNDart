const STATE_ENDPOINT = "/api/state";
const IMAGE_BASE = "/images/";

async function fetchState() {
    try {
        const res = await fetch(STATE_ENDPOINT, { cache: "no-store" });
        if (!res.ok) {
            console.error("Failed to fetch state", res.status);
            return;
        }
        const data = await res.json();
        renderState(data);
    } catch (err) {
        console.error("Error fetching state", err);
    }
}

function renderState(data) {
    const latestInteresting = data.latest_interesting;
    const gallery = data.gallery || [];
    const latestGenerated = data.latest_generated;

    renderGallery(gallery);
    renderInteresting(latestInteresting);
    renderLatest(latestGenerated);

    const countEl = document.getElementById("gallery-count");
    countEl.textContent = gallery.length
        ? `${gallery.length} saved images`
        : "No interesting images yet";
}

function renderGallery(gallery) {
    const grid = document.getElementById("gallery-grid");
    grid.innerHTML = "";

    gallery.forEach((item, index) => {
        const div = document.createElement("div");
        div.className = "thumb";

        const img = document.createElement("img");
        img.src = IMAGE_BASE + encodeURIComponent(item.filename);
        img.alt = "Interesting random image";

        const meta = document.createElement("div");
        meta.className = "thumb-meta";

        const firstModel = Object.keys(item.results || {})[0];
        const firstPred =
            firstModel && item.results[firstModel] && item.results[firstModel][0];

        if (firstPred) {
            const scorePct = (firstPred.score * 100).toFixed(1);
            meta.textContent = `${firstPred.label} · ${scorePct}%`;
        } else {
            const date = new Date(item.created_at + "Z");
            meta.textContent = date.toLocaleString();
        }

        div.appendChild(img);
        div.appendChild(meta);

        div.addEventListener("click", () => {
            setInteresting(item);
            document.querySelectorAll(".thumb").forEach((el) => el.classList.remove("active"));
            div.classList.add("active");
        });

        if (index === 0) {
            div.classList.add("active");
        }

        grid.appendChild(div);
    });
}

function renderInteresting(item) {
    if (!item) {
        const imgEl = document.getElementById("interesting-image");
        imgEl.removeAttribute("src");
        document.getElementById("interesting-title").textContent =
            "Waiting for the first interesting image…";
        document.getElementById("interesting-meta").textContent = "";
        document.getElementById("interesting-predictions").innerHTML = "";
        clearOverlays("interesting-overlays");
        return;
    }
    setInteresting(item);
}

function setInteresting(item) {
    const imgEl = document.getElementById("interesting-image");
    imgEl.src = IMAGE_BASE + encodeURIComponent(item.filename);

    document.getElementById("interesting-title").textContent = item.filename;
    const date = new Date(item.created_at + "Z");
    document.getElementById("interesting-meta").textContent =
        `Saved ${date.toLocaleString()}`;

    renderPredictions("interesting-predictions", item.results);
    renderOverlays("interesting-overlays", item.results);
}

function renderLatest(item) {
    const imgEl = document.getElementById("latest-image");

    if (!item) {
        imgEl.removeAttribute("src");
        document.getElementById("latest-meta").textContent =
            "Waiting for the first generated image…";
        document.getElementById("latest-predictions").innerHTML = "";
        clearOverlays("latest-overlays");
        return;
    }

    imgEl.src = IMAGE_BASE + encodeURIComponent(item.filename);

    const date = new Date(item.created_at + "Z");
    const status = item.interesting ? "Marked interesting" : "Not interesting";
    document.getElementById("latest-meta").textContent =
        `${status} · ${date.toLocaleString()}`;

    renderPredictions("latest-predictions", item.results);
    renderOverlays("latest-overlays", item.results);
}

function renderPredictions(containerId, results) {
    const container = document.getElementById(containerId);
    container.innerHTML = "";
    if (!results) return;

    Object.entries(results).forEach(([modelName, detections]) => {
        const block = document.createElement("div");
        block.className = "prediction-block";

        const h3 = document.createElement("h3");
        h3.textContent = modelName;
        block.appendChild(h3);

        const ul = document.createElement("ul");
        ul.className = "prediction-list";

        if (!detections || detections.length === 0) {
            const li = document.createElement("li");
            li.textContent = "No strong detections";
            ul.appendChild(li);
        } else {
            detections.forEach((det) => {
                const li = document.createElement("li");
                const scorePct = (det.score * 100).toFixed(2);
                li.textContent = `${det.label} · ${scorePct}%`;
                ul.appendChild(li);
            });
        }

        block.appendChild(ul);
        container.appendChild(block);
    });
}

function clearOverlays(containerId) {
    const overlay = document.getElementById(containerId);
    if (overlay) overlay.innerHTML = "";
}

function renderOverlays(containerId, results) {
    const overlay = document.getElementById(containerId);
    if (!overlay) return;
    overlay.innerHTML = "";
    if (!results) return;

    Object.values(results).forEach((detections) => {
        if (!detections) return;
        detections.forEach((det) => {
            if (!det.box) return;

            const box = det.box;
            const left = box.x_min * 100;
            const top = box.y_min * 100;
            const width = (box.x_max - box.x_min) * 100;
            const height = (box.y_max - box.y_min) * 100;

            const boxEl = document.createElement("div");
            boxEl.className = "bbox";
            boxEl.style.left = left + "%";
            boxEl.style.top = top + "%";
            boxEl.style.width = width + "%";
            boxEl.style.height = height + "%";

            const labelEl = document.createElement("div");
            labelEl.className = "bbox-label";
            const scorePct = (det.score * 100).toFixed(1);
            labelEl.textContent = `${det.label} (${scorePct}%)`;

            boxEl.appendChild(labelEl);
            overlay.appendChild(boxEl);
        });
    });
}

window.addEventListener("DOMContentLoaded", () => {
    fetchState();
    // Poll every 5 seconds for new images and updates
    setInterval(fetchState, 5000);
});
