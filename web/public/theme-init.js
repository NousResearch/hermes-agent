(() => {
  try {
    const raw = window.localStorage.getItem("madronis-ux-theme");
    const parsed = raw ? JSON.parse(raw) : {};
    const mode =
      parsed.mode === "light" || parsed.mode === "dark" || parsed.mode === "system"
        ? parsed.mode
        : "dark";
    const resolved =
      mode === "system"
        ? window.matchMedia("(prefers-color-scheme: light)").matches
          ? "light"
          : "dark"
        : mode;
    const contrast = parsed.contrast === "high" ? "high" : "standard";
    const density =
      parsed.density === "compact" || parsed.density === "generous"
        ? parsed.density
        : "standard";
    const root = document.documentElement;
    root.dataset.uxTheme = resolved;
    root.dataset.theme = resolved;
    root.dataset.uxAccent = "purple";
    root.dataset.uxContrast = contrast;
    root.dataset.uxDensity = density;
    root.style.colorScheme = resolved;
  } catch {
    document.documentElement.dataset.uxTheme = "dark";
    document.documentElement.dataset.theme = "dark";
    document.documentElement.dataset.uxAccent = "purple";
    document.documentElement.style.colorScheme = "dark";
  }
})();
