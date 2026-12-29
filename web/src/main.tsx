import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import "./index.css";
import App from "./App";
import { ProfileProvider } from "./contexts/ProfileProvider";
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

// Outside the sign-in gate the page carries no credential: this tab holds one only after a
// launch link from `hermes dashboard` (kept across reloads in its sessionStorage).
const signedIn = !!window.__HERMES_AUTH_REQUIRED__ || adoptLaunchSession(HERMES_BASE_PATH);

createRoot(document.getElementById("root")!).render(
  signedIn ? (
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
