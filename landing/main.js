(() => {
  const storageKey = "local-ai-landing-theme";
  const statusEl = document.getElementById("landing-status");
  const isLocalHost =
    location.hostname === "127.0.0.1" ||
    location.hostname === "localhost" ||
    location.hostname === "[::1]";
  const openLocalBtn = document.getElementById("open-local-app-btn");
  if (openLocalBtn && isLocalHost) {
    openLocalBtn.hidden = false;
  }

  function announce(msg) {
    if (!statusEl || !msg) return;
    statusEl.textContent = "";
    requestAnimationFrame(() => {
      statusEl.textContent = msg;
    });
  }

  function applyTheme(mode) {
    const root = document.documentElement;
    root.classList.remove("theme-light", "theme-dark");
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (mode === "light" || mode === "dark") {
      root.classList.add(`theme-${mode}`);
      if (meta) meta.setAttribute("content", mode);
    } else if (meta) {
      meta.setAttribute("content", "light dark");
    }
  }

  try {
    const saved = localStorage.getItem(storageKey);
    if (saved === "light" || saved === "dark") applyTheme(saved);
  } catch {
    // ignore storage errors
  }

  document.getElementById("landing-theme-toggle")?.addEventListener("click", () => {
    const sysDark = window.matchMedia?.("(prefers-color-scheme: dark)").matches;
    const current = document.documentElement.classList.contains("theme-dark")
      ? "dark"
      : document.documentElement.classList.contains("theme-light")
        ? "light"
        : sysDark
          ? "dark"
          : "light";
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    try {
      localStorage.setItem(storageKey, next);
    } catch {
      // ignore storage errors
    }
    announce(`Switched to ${next} theme.`);
  });

  function setupTablist(tablistId, map) {
    const tablist = document.getElementById(tablistId);
    if (!tablist) return;
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));

    const activate = (target, focusTab = false) => {
      for (const tab of tabs) {
        const selected = tab === target;
        tab.setAttribute("aria-selected", String(selected));
        tab.setAttribute("tabindex", selected ? "0" : "-1");
        const panel = document.getElementById(map[tab.id]);
        if (panel) panel.hidden = !selected;
      }
      if (focusTab) target.focus();
    };

    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", event => {
        let next = null;
        if (event.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
        else if (event.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
        else if (event.key === "Home") next = tabs[0];
        else if (event.key === "End") next = tabs[tabs.length - 1];
        if (!next) return;
        event.preventDefault();
        activate(next, true);
      });
    });
  }

  setupTablist("showcase-tabs", {
    "sc-tab-chat": "sc-panel-chat",
    "sc-tab-doc": "sc-panel-doc",
    "sc-tab-models": "sc-panel-models",
    "sc-tab-api": "sc-panel-api",
  });

  const apiPanelMap = {
    "api-tab-curl": "api-panel-curl",
    "api-tab-py": "api-panel-py",
    "api-tab-js": "api-panel-js",
  };
  setupTablist("api-tabs", apiPanelMap);

  for (const btn of document.querySelectorAll(".copy-btn")) {
    btn.addEventListener("click", async () => {
      let text = "";
      if (btn.dataset.copyTarget === "api-active") {
        const activeTab = document.querySelector('#api-tabs [role="tab"][aria-selected="true"]');
        const panel = activeTab ? document.getElementById(apiPanelMap[activeTab.id]) : null;
        text = panel?.textContent?.trim() ?? "";
      } else if (btn.dataset.copyId) {
        text = document.getElementById(btn.dataset.copyId)?.textContent?.trim() ?? "";
      }
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        const orig = btn.textContent;
        btn.textContent = "Copied";
        announce("Copied to clipboard.");
        setTimeout(() => {
          btn.textContent = orig;
        }, 1800);
      } catch {
        announce("Copy failed. Select and copy manually.");
      }
    });
  }

  const demoFrame = document.getElementById("youtube-demo-frame");
  const playBtn = document.getElementById("youtube-play-btn");
  if (demoFrame && playBtn) {
    playBtn.addEventListener("click", () => {
      const videoId = demoFrame.dataset.videoId;
      if (!videoId) return;
      const iframe = document.createElement("iframe");
      iframe.src = `https://www.youtube-nocookie.com/embed/${encodeURIComponent(videoId)}?autoplay=1&rel=0`;
      iframe.title = "Local AI — Private AI on your Mac (Demo)";
      iframe.allow =
        "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share";
      iframe.allowFullscreen = true;
      iframe.referrerPolicy = "strict-origin-when-cross-origin";
      demoFrame.replaceChildren(iframe);
      announce("Loading demo video player.");
    });
  }
})();
