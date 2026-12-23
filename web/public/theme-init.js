(function initColorScheme() {
  var value = null;
  try {
    value = localStorage.getItem("color-scheme");
    if (value !== "light" && value !== "dark") {
      var legacy = localStorage.getItem("local-mlx-theme");
      if (legacy === "light" || legacy === "dark") {
        value = legacy;
        localStorage.setItem("color-scheme", legacy);
        localStorage.removeItem("local-mlx-theme");
      }
    }
  } catch (_) {
    value = null;
  }

  if (value === "light" || value === "dark") {
    var meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.setAttribute("content", value);
    var root = document.documentElement;
    root.classList.remove("a2ui-light", "a2ui-dark");
    root.classList.add(value === "dark" ? "a2ui-dark" : "a2ui-light");
  }
})();
