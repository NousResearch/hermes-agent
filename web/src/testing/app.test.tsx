import { MotionProvider } from "@madronis/motion";
import { ToastProvider, TooltipProvider } from "@madronis/react";
import { ThemeProvider } from "@madronis/themes";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type React from "react";
import { describe, expect, it } from "vitest";
import { App, type DashboardTab } from "@/App";
import { HermesGatewayClient, type WebSocketLike } from "@/api/gatewayClient";
import type { RpcRequest } from "@/api/types";
import { SafeMarkdown } from "@/components/SafeMarkdown";
import { ThemeAttributesBridge } from "@/theme/ThemeAttributesBridge";
import { expectNoA11yViolations } from "./setup";

class ScriptedWebSocket implements WebSocketLike {
  readyState = 0;
  onopen: ((event: Event) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  readonly sent: RpcRequest[] = [];

  open(): void {
    this.readyState = 1;
    this.onopen?.(new Event("open"));
  }

  emit(payload: unknown): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(payload) }));
  }

  send(data: string): void {
    const req = JSON.parse(data) as RpcRequest;
    this.sent.push(req);

    if (req.method === "auth") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: { authenticated: true },
        }),
      );
    } else if (req.method === "health") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: { status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" },
        }),
      );
    } else if (req.method === "session.create") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: {
            id: "sess-created",
            title: "Fresh Web Session",
            platform: "ws",
            provider: "gateway",
            model: typeof req.params.model === "string" ? req.params.model : "hermes",
            cwd: "/",
            usage: { input_tokens: 0, output_tokens: 0 },
            message_count: 0,
            created_at: "2026-12-13T02:00:00Z",
            updated_at: "2026-12-13T02:00:00Z",
          },
        }),
      );
    } else if (req.method === "session.list") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: [
            {
              id: "sess-alpha",
              title: "Release Audit",
              platform: "ws",
              provider: "gateway",
              model: "hermes",
              cwd: "/workspace/project",
              usage: { input_tokens: 120, output_tokens: 80 },
              message_count: 2,
              created_at: "2026-12-13T01:00:00Z",
              updated_at: "2026-12-13T01:05:00Z",
            },
          ],
        }),
      );
    } else if (req.method === "session.history") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: [
            {
              role: "user",
              content: "Summarize gateway status",
              created_at: "2026-12-13T01:00:00Z",
            },
          ],
        }),
      );
    } else if (req.method === "cron.list") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: [
            {
              id: "cron-1",
              name: "Nightly Health Sweep",
              schedule: "0 2 * * *",
              prompt: "Check cluster health",
              platform: "cron",
              enabled: true,
              created_at: "2026-12-12T00:00:00Z",
            },
          ],
        }),
      );
    } else if (req.method === "turn.steer") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: { session_id: req.params.session_id, queued: true },
        }),
      );
    } else if (req.method === "turn.cancel") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: { session_id: req.params.session_id, cancelled: true },
        }),
      );
    } else if (req.method === "approval.respond") {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          result: { approval_id: req.params.approval_id, accepted: true },
        }),
      );
    } else if (
      req.method === "tools.list" ||
      req.method === "skills.list" ||
      req.method === "memory.list" ||
      req.method === "kanban.list"
    ) {
      queueMicrotask(() =>
        this.emit({
          jsonrpc: "2.0",
          id: req.id,
          error: { code: -32601, message: "Method not found" },
        }),
      );
    }
  }

  close(): void {
    this.readyState = 3;
  }
}

function renderWithProviders(
  ui: React.ReactElement,
  defaultMode: "dark" | "light" = "dark",
): ReturnType<typeof render> {
  window.localStorage.clear();
  return render(
    <ThemeProvider config={{ defaultAccent: "purple", defaultMode }}>
      <ThemeAttributesBridge />
      <MotionProvider reducedMotion="always">
        <TooltipProvider>
          <ToastProvider>{ui}</ToastProvider>
        </TooltipProvider>
      </MotionProvider>
    </ThemeProvider>,
  );
}

describe("SafeMarkdown XSS defense", () => {
  it("renders raw HTML and javascript: links inertly without executing markup", () => {
    const payload =
      "<script>window.__xss=1</script><img src=x onerror=alert(1)> [evil](javascript:alert(1)) [safe](https://madronis.dev)";
    const { container } = render(<SafeMarkdown text={payload} />);

    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector('a[href^="javascript:"]')).toBeNull();
    expect(screen.getByText(/<script>window\.__xss=1<\/script>/)).toBeInTheDocument();
    const safeLink = screen.getByRole("link", { name: "safe" });
    expect(safeLink).toHaveAttribute("href", "https://madronis.dev");
    expect(safeLink).toHaveAttribute("rel", "noopener noreferrer");
  });
});

describe("Hermes Dashboard App", () => {
  it("handles live streaming events, Escape-to-Deny approval, /steer, and turn cancel", async () => {
    const ws = new ScriptedWebSocket();
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      webSocketFactory: () => {
        queueMicrotask(() => ws.open());
        return ws;
      },
    });

    renderWithProviders(<App autoConnect={true} client={client} initialTab="chat" />, "dark");

    await waitFor(() => {
      expect(screen.getByText("Gateway Online")).toBeInTheDocument();
    });

    // Simulate live streaming events pushed from gateway
    act(() => {
      ws.emit({
        jsonrpc: "2.0",
        method: "event",
        params: {
          session_id: "sess-alpha",
          event: { type: "turn_started", session_id: "sess-alpha", turn: 1 },
        },
      });
      ws.emit({
        jsonrpc: "2.0",
        method: "event",
        params: {
          session_id: "sess-alpha",
          event: { type: "reasoning_delta", delta: "Checking workspace state." },
        },
      });
      ws.emit({
        jsonrpc: "2.0",
        method: "event",
        params: {
          session_id: "sess-alpha",
          event: { type: "tool_started", call_id: "t-1", name: "read_file", summary: "Cargo.toml" },
        },
      });
      ws.emit({
        jsonrpc: "2.0",
        method: "event",
        params: {
          session_id: "sess-alpha",
          event: {
            type: "approval_requested",
            call_id: "ap-7",
            tool: "terminal",
            command_preview: "rm -rf /tmp/demo",
            risk: "critical",
            reason: "Confirm shell removal",
          },
        },
      });
    });

    expect(screen.getByText("Checking workspace state.")).toBeInTheDocument();
    expect(screen.getByText("read_file")).toBeInTheDocument();
    expect(screen.getByRole("alertdialog")).toBeInTheDocument();

    // Press Escape to fail-closed Deny
    fireEvent.keyDown(window, { key: "Escape" });

    await waitFor(() => {
      expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument();
    });
    expect(
      ws.sent.some(
        (req) =>
          req.method === "approval.respond" &&
          req.params.approval_id === "ap-7" &&
          req.params.session_id === "sess-alpha" &&
          req.params.choice === "deny",
      ),
    ).toBe(true);

    // Mid-turn /steer and Cancel Turn controls
    const steerBox = screen.getByLabelText(/Mid-turn steering/i);
    fireEvent.change(steerBox, { target: { value: "keep output concise" } });
    fireEvent.click(screen.getByRole("button", { name: /Send \/steer/i }));

    await waitFor(() => {
      expect(
        ws.sent.some(
          (req) => req.method === "turn.steer" && req.params.prompt === "keep output concise",
        ),
      ).toBe(true);
    });

    fireEvent.click(screen.getByRole("button", { name: /Cancel Turn/i }));
    await waitFor(() => {
      expect(ws.sent.some((req) => req.method === "turn.cancel")).toBe(true);
    });
  });

  it("passes axe-core a11y audit with zero violations in Dark mode across dashboard views", async () => {
    const client = new HermesGatewayClient({ baseUrl: "http://127.0.0.1:8787" });
    const tabs: DashboardTab[] = ["chat", "sessions", "operations", "settings"];

    for (const tab of tabs) {
      const { container, unmount } = renderWithProviders(
        <App autoConnect={false} client={client} initialTab={tab} />,
        "dark",
      );
      expect(document.documentElement.dataset.uxTheme).toBe("dark");
      await expectNoA11yViolations(container);
      unmount();
    }
  });

  it("passes axe-core a11y audit with zero violations in Light mode across dashboard views", async () => {
    const client = new HermesGatewayClient({ baseUrl: "http://127.0.0.1:8787" });
    const tabs: DashboardTab[] = ["chat", "sessions", "operations", "settings"];

    for (const tab of tabs) {
      const { container, unmount } = renderWithProviders(
        <App autoConnect={false} client={client} initialTab={tab} />,
        "light",
      );
      expect(document.documentElement.dataset.uxTheme).toBe("light");
      await expectNoA11yViolations(container);
      unmount();
    }
  });

  it("lists sessions, inspects history, creates a new session, and displays live cron jobs", async () => {
    const ws = new ScriptedWebSocket();
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      webSocketFactory: () => {
        queueMicrotask(() => ws.open());
        return ws;
      },
    });

    renderWithProviders(<App autoConnect={true} client={client} initialTab="sessions" />, "dark");

    await waitFor(() => {
      expect(screen.getAllByText("Release Audit").length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.getByText("Summarize gateway status")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^New$/i }));
    await waitFor(() => {
      expect(screen.getAllByText("Fresh Web Session").length).toBeGreaterThanOrEqual(1);
    });

    // Switch to Operations and verify live cron.list data
    fireEvent.click(screen.getByRole("button", { name: /Operations/i }));
    const cronTab = screen.getByRole("tab", { name: /Cron \(1\)/i });
    fireEvent.mouseDown(cronTab);
    fireEvent.click(cronTab);
    await waitFor(() => {
      expect(screen.getByText("Nightly Health Sweep")).toBeInTheDocument();
    });
  });

  it("keeps optional bearer token out of localStorage and measures /healthz latency in Settings", async () => {
    window.localStorage.clear();
    window.sessionStorage.clear();
    const ws = new ScriptedWebSocket();
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async () =>
        new Response(
          JSON.stringify({ status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      webSocketFactory: () => {
        queueMicrotask(() => ws.open());
        return ws;
      },
    });

    renderWithProviders(<App autoConnect={false} client={client} initialTab="settings" />, "dark");

    const tokenInput = screen.getByLabelText(/Optional Bearer Token/i);
    expect(tokenInput).toHaveAttribute("type", "password");
    fireEvent.change(tokenInput, { target: { value: "ephemeral-secret-42" } });
    fireEvent.click(screen.getByRole("button", { name: /Save & Connect/i }));

    await waitFor(() => {
      expect(screen.getByText("Gateway Online")).toBeInTheDocument();
    });
    expect(ws.sent[0]).toMatchObject({
      method: "auth",
      params: { token: "ephemeral-secret-42" },
    });
    expect(window.sessionStorage.getItem("hermes.gateway.bearerToken")).toBe("ephemeral-secret-42");
    expect(JSON.stringify(window.localStorage)).not.toContain("ephemeral-secret-42");

    fireEvent.click(screen.getByRole("button", { name: /Clear Token/i }));
    expect(window.sessionStorage.getItem("hermes.gateway.bearerToken")).toBeNull();
  });

  it("wires the SessionsView model switcher and OperationsView Toolsets tab through App", async () => {
    const ws = new ScriptedWebSocket();
    const modelPosts: Array<{ url: string; body: string }> = [];
    let lockWrites = false;
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        const parsed = new URL(url);
        if (parsed.pathname === "/v1/models") {
          return new Response(
            JSON.stringify({
              object: "list",
              data: [{ id: "hermes", object: "model", created: 1, owned_by: "system" }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (parsed.pathname === "/v1/toolsets") {
          return new Response(
            JSON.stringify({
              toolsets: [{ name: "core", tool_count: 1, tools: ["read_file"] }],
              count: 1,
              total_tools: 1,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (init?.method === "POST" && parsed.pathname === "/api/sessions/sess-alpha/model") {
          const body = String(init.body ?? "");
          modelPosts.push({ url, body });
          if (lockWrites) {
            return new Response(
              JSON.stringify({ error: { message: "Gateway is managed (read-only)." } }),
              { status: 409, headers: { "Content-Type": "application/json" } },
            );
          }
          const payload = JSON.parse(body) as { model: string };
          return new Response(
            JSON.stringify({ session_id: "sess-alpha", model: payload.model, scope: "agent" }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({ status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
      webSocketFactory: () => {
        queueMicrotask(() => ws.open());
        return ws;
      },
    });

    const { container } = renderWithProviders(
      <App autoConnect={true} client={client} initialTab="sessions" />,
      "dark",
    );

    await waitFor(() => {
      expect(screen.getAllByText("Release Audit").length).toBeGreaterThanOrEqual(1);
    });
    const input = screen.getByLabelText(/Active model/i);
    await waitFor(() => expect(input).toBeEnabled());

    fireEvent.change(input, { target: { value: "claude-sonnet-4" } });
    fireEvent.click(screen.getByRole("button", { name: /Switch model/i }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/claude-sonnet-4/i));
    expect(modelPosts).toEqual([
      {
        url: "http://127.0.0.1:8787/api/sessions/sess-alpha/model",
        body: JSON.stringify({ model: "claude-sonnet-4" }),
      },
    ]);

    // 409 managed lock disables the switcher and resets the rejected draft
    lockWrites = true;
    fireEvent.change(input, { target: { value: "gpt-4o" } });
    fireEvent.click(screen.getByRole("button", { name: /Switch model/i }));
    await waitFor(() => {
      expect(screen.getByText(/Managed installation \(read-only\)/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/Active model/i)).toHaveValue("claude-sonnet-4");
    });
    expect(screen.getByLabelText(/Active model/i)).toBeDisabled();
    expect(screen.getByRole("button", { name: /Switch model/i })).toBeDisabled();
    await expectNoA11yViolations(container);

    // Operations -> Toolsets tab reflects GET /v1/toolsets
    fireEvent.click(screen.getByRole("button", { name: /Operations/i }));
    const toolsetsTab = await screen.findByRole("tab", { name: /Toolsets \(1\)/i });
    fireEvent.mouseDown(toolsetsTab);
    fireEvent.click(toolsetsTab);
    expect(await screen.findByText("read_file")).toBeInTheDocument();
  });

  it("wires the OperationsView Skills tab through App", async () => {
    const ws = new ScriptedWebSocket();
    const client = new HermesGatewayClient({
      baseUrl: "http://127.0.0.1:8787",
      fetchImpl: async (input) => {
        const url = typeof input === "string" ? input : input.toString();
        const parsed = new URL(url);
        if (parsed.pathname === "/v1/skills") {
          return new Response(
            JSON.stringify({
              skills: [
                {
                  name: "arxiv-search",
                  description: "Search research preprints",
                  category: "research",
                },
              ],
              count: 1,
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(
          JSON.stringify({ status: "ok", protocol: "hermes-gateway-v1", version: "0.2.0" }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      },
      webSocketFactory: () => {
        queueMicrotask(() => ws.open());
        return ws;
      },
    });

    const { container } = renderWithProviders(
      <App autoConnect={true} client={client} initialTab="operations" />,
      "dark",
    );

    const skillsTab = await screen.findByRole("tab", { name: /Skills \(1\)/i });
    fireEvent.mouseDown(skillsTab);
    fireEvent.click(skillsTab);
    expect(await screen.findByText("arxiv-search")).toBeInTheDocument();
    expect(screen.getByText("Search research preprints")).toBeInTheDocument();
    expect(screen.getByText("research")).toBeInTheDocument();
    await expectNoA11yViolations(container);
  });
});
