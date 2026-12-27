(() => {
  "use strict";

  const RELEASE_BASE = "https://github.com/johnyquest7/medDictate/releases/download/v1.2.0";

  // ----------------------------------------------------------------- OS detection for hero CTA & tabs
  const ua = (navigator.userAgent || "").toLowerCase();
  const platform = ((navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "").toLowerCase();
  const isMac = platform.includes("mac") || ua.includes("macintosh");

  const heroBtn = document.getElementById("hero-primary-download");
  const heroLabel = document.getElementById("hero-download-label");
  if (isMac && heroBtn && heroLabel) {
    heroBtn.href = `${RELEASE_BASE}/MedDictate-Installer-macOS.pkg`;
    heroLabel.textContent = "Download for macOS (.pkg)";
  }

  // ----------------------------------------------------------------- Mobile navigation toggle
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("primary-nav");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const open = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
    navLinks.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", () => {
        navLinks.classList.remove("open");
        navToggle.setAttribute("aria-expanded", "false");
      });
    });
  }

  // ----------------------------------------------------------------- Platform Download Tabs
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  function selectTab(targetId) {
    tabs.forEach((btn) => {
      const active = btn.id === targetId;
      btn.setAttribute("aria-selected", String(active));
      const panel = document.getElementById(btn.getAttribute("aria-controls"));
      if (panel) panel.hidden = !active;
    });
  }
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => selectTab(btn.id));
  });
  if (isMac) {
    selectTab("tab-macos");
  }

  // ----------------------------------------------------------------- Interactive Dictation Preview
  const PROFILES = {
    mlx: {
      label: "MLX BF16 + 6-gram LM",
      latency: "~0.25 s",
      hotkey: "Right ⌥",
      transcribeMs: 420,
    },
    cuda: {
      label: "CUDA BF16 + 6-gram LM",
      latency: "~0.20 s",
      hotkey: "Right Ctrl",
      transcribeMs: 360,
    },
    onnx: {
      label: "ONNX FP32 + 6-gram LM",
      latency: "~0.60 s",
      hotkey: "Right Ctrl",
      transcribeMs: 650,
    },
  };

  const SAMPLE_REPORT = [
    "EXAM TYPE: CT chest PE protocol.",
    "",
    "INDICATION: 54-year-old female, shortness of breath, evaluate for PE.",
    "",
    "FINDINGS: Pulmonary vasculature: The main PA is patent. There are filling defects in the segmental branches of the right lower lobe, compatible with acute PE. No saddle embolus. Lungs: No pneumothorax. Small bilateral effusions, right greater than left.",
    "",
    "IMPRESSION: Acute segmental PE, right lower lobe.",
  ].join("\n");

  const waveformEl = document.getElementById("sim-waveform");
  const statusEl = document.getElementById("sim-status");
  const outputEl = document.getElementById("sim-output");
  const modeLabelEl = document.getElementById("sim-mode-label");
  const latencyEl = document.getElementById("sim-latency");
  const dotEl = document.getElementById("sim-dot");
  const runBtn = document.getElementById("sim-run-btn");
  const copyBtn = document.getElementById("sim-copy-btn");
  const profileBtns = Array.from(document.querySelectorAll(".profile-btn"));

  let currentProfile = isMac ? "mlx" : "onnx";
  let animTimer = null;
  let seqTimers = [];

  // Build tactile waveform bars
  const BAR_COUNT = 20;
  const bars = [];
  if (waveformEl) {
    for (let i = 0; i < BAR_COUNT; i++) {
      const s = document.createElement("span");
      waveformEl.appendChild(s);
      bars.push(s);
    }
  }

  function renderFormattedReport(text) {
    if (!outputEl) return;
    outputEl.textContent = "";
    const lines = text.split("\n");
    lines.forEach((line, idx) => {
      const colonIdx = line.indexOf(":");
      if (colonIdx > 0 && line.slice(0, colonIdx) === line.slice(0, colonIdx).toUpperCase()) {
        const head = document.createElement("span");
        head.className = "section-head";
        head.textContent = line.slice(0, colonIdx + 1);
        outputEl.appendChild(head);
        outputEl.appendChild(document.createTextNode(line.slice(colonIdx + 1)));
      } else {
        outputEl.appendChild(document.createTextNode(line));
      }
      if (idx < lines.length - 1) {
        outputEl.appendChild(document.createTextNode("\n"));
      }
    });
  }

  function setProfile(key) {
    currentProfile = PROFILES[key] ? key : "onnx";
    const p = PROFILES[currentProfile];
    profileBtns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.profile === currentProfile)));
    if (modeLabelEl) modeLabelEl.textContent = p.label;
    if (latencyEl) latencyEl.textContent = p.latency;
    if (statusEl && !animTimer) {
      statusEl.textContent = `Ready · ${p.hotkey}`;
    }
  }

  function stopSimulation() {
    if (animTimer) {
      clearInterval(animTimer);
      animTimer = null;
    }
    seqTimers.forEach(clearTimeout);
    seqTimers = [];
    if (waveformEl) waveformEl.classList.remove("active");
    bars.forEach((b) => { b.style.height = "5px"; });
  }

  function runSimulation() {
    stopSimulation();
    const p = PROFILES[currentProfile];

    if (runBtn) runBtn.disabled = true;
    if (dotEl) {
      dotEl.classList.remove("is-transcribing");
      dotEl.classList.add("is-listening");
    }
    if (waveformEl) waveformEl.classList.add("active");
    if (statusEl) statusEl.textContent = `Listening (${p.hotkey}) · pre-encoding 20s chunks…`;
    if (outputEl) {
      outputEl.textContent = "Listening locally on device… speaking 43.8 s chest CT PE dictation (chunks streaming in background).";
    }

    animTimer = setInterval(() => {
      bars.forEach((b, idx) => {
        const wave = Math.sin(Date.now() / 130 + idx * 0.55) * 0.5 + 0.5;
        const h = Math.round(5 + wave * 17 * (0.5 + Math.random() * 0.5));
        b.style.height = `${h}px`;
      });
    }, 90);

    seqTimers.push(setTimeout(() => {
      if (animTimer) {
        clearInterval(animTimer);
        animTimer = null;
      }
      if (waveformEl) waveformEl.classList.remove("active");
      bars.forEach((b) => { b.style.height = "5px"; });
      if (dotEl) {
        dotEl.classList.remove("is-listening");
        dotEl.classList.add("is-transcribing");
      }
      if (statusEl) statusEl.textContent = `Decoding tail + 6-gram KenLM (${p.latency})…`;
    }, 1500));

    seqTimers.push(setTimeout(() => {
      if (dotEl) dotEl.classList.remove("is-transcribing");
      if (statusEl) statusEl.textContent = `Inserted & copied · ${p.latency} post-stop`;
      renderFormattedReport(SAMPLE_REPORT);
      if (runBtn) runBtn.disabled = false;
    }, 1500 + p.transcribeMs));
  }

  profileBtns.forEach((btn) => {
    btn.addEventListener("click", () => setProfile(btn.dataset.profile));
  });

  if (runBtn) {
    runBtn.addEventListener("click", runSimulation);
  }

  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(SAMPLE_REPORT);
        const orig = copyBtn.textContent;
        copyBtn.textContent = "Copied ✓";
        setTimeout(() => { copyBtn.textContent = orig; }, 1400);
      } catch {
        // Clipboard permission unavailable in non-secure context
      }
    });
  }

  // Initialize default view with real sample output visible immediately
  setProfile(currentProfile);
  renderFormattedReport(SAMPLE_REPORT);
})();
