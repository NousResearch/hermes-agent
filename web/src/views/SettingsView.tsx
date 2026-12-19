import { Alert, Badge, Button, Card, CardContent, CardHeader, CardTitle } from "@madronis/react";
import { useTheme } from "@madronis/themes";
import {
  Activity,
  Eye,
  EyeOff,
  KeyRound,
  Link2,
  Monitor,
  Moon,
  Plug,
  Sun,
  Trash2,
  Unplug,
} from "lucide-react";
import type React from "react";
import { useEffect, useId, useState } from "react";
import { getDefaultGatewayUrl } from "@/api/gatewayClient";
import type { ConnectionState, HealthResponse } from "@/api/types";

export interface SettingsViewProps {
  gatewayUrl: string;
  bearerToken: string;
  persistTokenInSession: boolean;
  connectionState: ConnectionState;
  activeWsUrl: string;
  health: HealthResponse | null;
  latencyMs: number | null;
  onSaveConnection: (
    nextUrl: string,
    nextToken: string,
    persistInSession: boolean,
  ) => Promise<void>;
  onClearToken: () => void;
  onConnect: () => Promise<void>;
  onDisconnect: () => void;
  onPingHealth: () => Promise<void>;
}

export function SettingsView({
  gatewayUrl,
  bearerToken,
  persistTokenInSession,
  connectionState,
  activeWsUrl,
  health,
  latencyMs,
  onSaveConnection,
  onClearToken,
  onConnect,
  onDisconnect,
  onPingHealth,
}: SettingsViewProps): React.JSX.Element {
  const { mode, resolvedTheme, contrast, setMode, setContrast } = useTheme();
  const [urlDraft, setUrlDraft] = useState(gatewayUrl);
  const [tokenDraft, setTokenDraft] = useState(bearerToken);
  const [persistDraft, setPersistDraft] = useState(persistTokenInSession);
  const [revealToken, setRevealToken] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setTokenDraft(bearerToken);
  }, [bearerToken]);

  const urlInputId = useId();
  const tokenInputId = useId();
  const persistId = useId();

  const handleSubmit = async (event: React.FormEvent): Promise<void> => {
    event.preventDefault();
    setValidationError(null);
    setSaving(true);
    try {
      await onSaveConnection(urlDraft, tokenDraft, persistDraft);
    } catch (error) {
      setValidationError(error instanceof Error ? error.message : "Invalid gateway configuration");
    } finally {
      setSaving(false);
    }
  };

  const handleResetDefaultUrl = (): void => {
    setUrlDraft(getDefaultGatewayUrl());
    setValidationError(null);
  };

  return (
    <div className="hermes-scroll flex h-full min-h-0 flex-col gap-4 overflow-y-auto">
      <div>
        <h2 className="m-0 text-base font-semibold tracking-tight text-content">
          Settings &amp; Connection
        </h2>
        <p className="mt-1 mb-0 text-xs text-content-muted">
          Configure Hermes gateway endpoint, session-scoped bearer credentials, live latency
          telemetry, and Madronis theme preferences.
        </p>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card surface="surface">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Link2 aria-hidden="true" className="h-4 w-4 text-accent-text" />
              <span>Gateway Connection</span>
            </CardTitle>
            <p className="mt-1 mb-0 text-xs text-content-muted">
              Defaults to <code>window.location.origin</code> when served directly by{" "}
              <code>hermes-gateway</code>. Bearer tokens stay in memory/sessionStorage only and are
              never sent in URL query strings.
            </p>
          </CardHeader>

          <CardContent className="space-y-4">
            {validationError ? <Alert description={validationError} tone="danger" /> : null}

            <form className="space-y-4" onSubmit={handleSubmit}>
              <div>
                <div className="mb-1 flex items-center justify-between gap-2">
                  <label
                    className="text-xs font-medium text-content-secondary"
                    htmlFor={urlInputId}
                  >
                    Gateway Base URL
                  </label>
                  <button
                    className="text-[11px] font-medium text-accent-text underline-offset-2 hover:underline"
                    onClick={handleResetDefaultUrl}
                    type="button"
                  >
                    Use current origin
                  </button>
                </div>
                <input
                  autoComplete="url"
                  className="w-full rounded-md border border-line-control bg-inset px-3 py-2 text-sm text-content placeholder:text-content-muted"
                  id={urlInputId}
                  onChange={(event) => setUrlDraft(event.target.value)}
                  placeholder="http://127.0.0.1:8787"
                  type="url"
                  value={urlDraft}
                />
              </div>

              <div>
                <label
                  className="mb-1 flex items-center gap-1.5 text-xs font-medium text-content-secondary"
                  htmlFor={tokenInputId}
                >
                  <KeyRound aria-hidden="true" className="h-3.5 w-3.5 text-accent-text" />
                  <span>Optional Bearer Token</span>
                </label>
                <div className="flex items-center gap-2">
                  <input
                    autoComplete="off"
                    className="flex-1 rounded-md border border-line-control bg-inset px-3 py-2 font-mono text-sm text-content placeholder:text-content-muted"
                    id={tokenInputId}
                    onChange={(event) => setTokenDraft(event.target.value)}
                    placeholder="Sent via Authorization header only"
                    spellCheck={false}
                    type={revealToken ? "text" : "password"}
                    value={tokenDraft}
                  />
                  <button
                    aria-label={revealToken ? "Hide bearer token" : "Show bearer token"}
                    className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-line-subtle bg-inset text-content-secondary hover:border-accent hover:text-content"
                    onClick={() => setRevealToken((prev) => !prev)}
                    type="button"
                  >
                    {revealToken ? (
                      <EyeOff aria-hidden="true" className="h-4 w-4" />
                    ) : (
                      <Eye aria-hidden="true" className="h-4 w-4" />
                    )}
                  </button>
                </div>

                <label
                  className="mt-2 inline-flex cursor-pointer items-center gap-2 text-xs text-content-muted"
                  htmlFor={persistId}
                >
                  <input
                    checked={persistDraft}
                    id={persistId}
                    onChange={(event) => setPersistDraft(event.target.checked)}
                    type="checkbox"
                  />
                  <span>Keep token in browser sessionStorage for this tab only</span>
                </label>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  disabled={saving}
                  leftIcon={<Plug aria-hidden="true" className="h-4 w-4" />}
                  type="submit"
                  variant="primary"
                >
                  {saving ? "Connecting…" : "Save & Connect"}
                </Button>
                {connectionState === "connected" ? (
                  <Button
                    leftIcon={<Unplug aria-hidden="true" className="h-4 w-4" />}
                    onClick={onDisconnect}
                    variant="secondary"
                  >
                    Disconnect
                  </Button>
                ) : (
                  <Button onClick={() => void onConnect()} variant="secondary">
                    Reconnect
                  </Button>
                )}
                {tokenDraft || bearerToken ? (
                  <Button
                    leftIcon={<Trash2 aria-hidden="true" className="h-4 w-4" />}
                    onClick={() => {
                      setTokenDraft("");
                      onClearToken();
                    }}
                    variant="danger"
                  >
                    Clear Token
                  </Button>
                ) : null}
              </div>
            </form>
          </CardContent>
        </Card>

        <div className="space-y-4">
          <Card surface="surface">
            <CardHeader className="flex flex-row items-center justify-between gap-2">
              <div>
                <CardTitle className="flex items-center gap-2 text-base">
                  <Activity aria-hidden="true" className="h-4 w-4 text-accent-text" />
                  <span>Live Telemetry &amp; Health</span>
                </CardTitle>
                <p className="mt-1 mb-0 text-xs text-content-muted">
                  Measured against <code>GET /healthz</code> and WebSocket RPC state.
                </p>
              </div>
              <Button onClick={() => void onPingHealth()} size="sm" variant="secondary">
                Ping /healthz
              </Button>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg border border-line-subtle bg-inset p-3">
                <div className="text-content-muted">WebSocket State</div>
                <div className="mt-1 font-semibold capitalize text-content">{connectionState}</div>
              </div>
              <div className="rounded-lg border border-line-subtle bg-inset p-3">
                <div className="text-content-muted">Health Latency</div>
                <div className="mt-1 tabular-nums font-semibold text-content">
                  {latencyMs !== null ? `${latencyMs} ms` : "—"}
                </div>
              </div>
              <div className="rounded-lg border border-line-subtle bg-inset p-3">
                <div className="text-content-muted">Protocol</div>
                <div className="mt-1 font-mono text-content">{health?.protocol ?? "—"}</div>
              </div>
              <div className="rounded-lg border border-line-subtle bg-inset p-3">
                <div className="text-content-muted">Gateway Version</div>
                <div className="mt-1 font-mono text-content">{health?.version ?? "—"}</div>
              </div>
              <div className="col-span-2 rounded-lg border border-line-subtle bg-inset p-3">
                <div className="text-content-muted">Active WebSocket Endpoint</div>
                <code className="mt-1 block truncate text-accent-text">
                  {activeWsUrl || "Not connected"}
                </code>
              </div>
            </CardContent>
          </Card>

          <Card surface="surface">
            <CardHeader>
              <CardTitle className="text-base">Appearance &amp; Accessibility</CardTitle>
              <p className="mt-1 mb-0 text-xs text-content-muted">
                Madronis Obsidian-Violet palette powered by <code>@madronis/themes</code>.
              </p>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-medium text-content-secondary">Color Theme</span>
                  <Badge tone="accent">Active: {resolvedTheme}</Badge>
                </div>
                <fieldset className="m-0 grid grid-cols-3 gap-2 border-0 p-0">
                  <legend className="sr-only">Color theme mode</legend>
                  {(
                    [
                      { id: "dark", label: "Dark", Icon: Moon },
                      { id: "light", label: "Light", Icon: Sun },
                      { id: "system", label: "System", Icon: Monitor },
                    ] as const
                  ).map(({ id, label, Icon }) => (
                    <button
                      aria-pressed={mode === id}
                      className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                        mode === id
                          ? "border-accent bg-accent-tint text-content"
                          : "border-line-subtle bg-inset text-content-secondary hover:border-line-control"
                      }`}
                      key={id}
                      onClick={() => setMode(id)}
                      type="button"
                    >
                      <Icon aria-hidden="true" className="h-3.5 w-3.5" />
                      <span>{label}</span>
                    </button>
                  ))}
                </fieldset>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-line-subtle bg-inset px-3 py-2.5">
                <div>
                  <div className="text-xs font-medium text-content">High Contrast Borders</div>
                  <div className="text-[11px] text-content-muted">
                    Strengthens borders and muted inks for WCAG AAA readability.
                  </div>
                </div>
                <Button
                  aria-pressed={contrast === "high"}
                  onClick={() => setContrast(contrast === "high" ? "standard" : "high")}
                  size="sm"
                  variant={contrast === "high" ? "primary" : "secondary"}
                >
                  {contrast === "high" ? "Enabled" : "Standard"}
                </Button>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
