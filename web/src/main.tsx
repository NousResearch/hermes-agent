import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import "./index.css";
import App from "./App";
import { ProfileProvider } from "./contexts/ProfileProvider";
import MiniApp from "./miniapp/MiniApp";
import { SystemActionsProvider } from "./contexts/SystemActions";
import { I18nProvider } from "./i18n";
import { exposePluginSDK } from "./plugins";
import { ThemeProvider } from "./themes";
import { HERMES_BASE_PATH } from "./lib/api";
import { adoptLaunchSession } from "./lib/launch-session";
import { LaunchLinkRequired } from "./components/LaunchLinkRequired";
import { startChunkLoadRecovery } from "./lib/chunk-load-recovery";

// Before the first render, so the first lazy route is covered too. The dev
// server has no hashed build to go stale.
if (import.meta.env.PROD) startChunkLoadRecovery();

// Expose the plugin SDK before rendering so plugins loaded via <script>
// can access React, components, etc. immediately.
exposePluginSDK();

// The Telegram Mini App is a deliberately separate root, not a route nested
// inside <App>: <App> unconditionally renders the full desktop shell
// (sidebar, ThemeProvider-driven CSS vars, i18n chrome) around every one of
// its <Routes>, none of which belongs in a phone-sized Telegram WebView --
// and the Mini App's own 5-palette system (miniapp/palettes.css) is
// deliberately independent of the desktop ThemeProvider's CSS variables, so
// mounting it inside that provider risks the two token sets colliding.
// Branching here, before any of that mounts, keeps the two surfaces fully
// isolated. hermes_cli/web_server.py's mount_spa() SPA-fallback catch-all
// already serves this same index.html/bundle for /miniapp with no backend
// changes needed -- this client-side check is the only routing decision.
// The Mini App authenticates with Telegram initData, so it sits outside the launch-link gate.
const isMiniApp = window.location.pathname.replace(HERMES_BASE_PATH || "", "").startsWith("/miniapp");

// Outside the sign-in gate the page carries no credential: this tab holds one only after a
// launch link from `hermes dashboard` (kept across reloads in its sessionStorage).
const signedIn = !!window.__HERMES_AUTH_REQUIRED__ || adoptLaunchSession(HERMES_BASE_PATH);

createRoot(document.getElementById("root")!).render(
  isMiniApp ? (
    <MiniApp />
  ) : signedIn ? (
    <BrowserRouter basename={HERMES_BASE_PATH || undefined}>
      <I18nProvider>
        <ThemeProvider>
          <SystemActionsProvider>
            {/* Above App, so its plugin loader follows the selected profile. */}
            <ProfileProvider>
              <App />
            </ProfileProvider>
          </SystemActionsProvider>
        </ThemeProvider>
      </I18nProvider>
    </BrowserRouter>
  ) : (
    <LaunchLinkRequired />
  ),
);
