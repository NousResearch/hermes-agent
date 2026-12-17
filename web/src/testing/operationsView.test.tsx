import { MotionProvider } from "@madronis/motion";
import { ToastProvider, TooltipProvider } from "@madronis/react";
import { ThemeProvider } from "@madronis/themes";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type React from "react";
import { describe, expect, it, vi } from "vitest";
import type { CronJobRecord, MemoryEntry, SessionMetadata } from "@/api/types";
import { ThemeAttributesBridge } from "@/theme/ThemeAttributesBridge";
import { OperationsView } from "@/views/OperationsView";
import { SessionsView } from "@/views/SessionsView";
import { expectNoA11yViolations } from "./setup";

function Providers({ children }: { children: React.ReactNode }): React.JSX.Element {
  return (
    <ThemeProvider config={{ defaultAccent: "purple", defaultMode: "dark" }}>
      <ThemeAttributesBridge />
      <MotionProvider reducedMotion="always">
        <TooltipProvider>
          <ToastProvider>{children}</ToastProvider>
        </TooltipProvider>
      </MotionProvider>
    </ThemeProvider>
  );
}

function renderWithProviders(ui: React.ReactElement): ReturnType<typeof render> {
  return render(ui, { wrapper: Providers });
}

const SAMPLE_JOB: CronJobRecord = {
  id: "job-1",
  name: "Nightly Health Sweep",
  schedule: "0 2 * * *",
  prompt: "Check cluster health",
  platform: "cli",
  enabled: true,
  created_at: "2026-12-17T00:00:00Z",
};

const SAMPLE_MEMORY: MemoryEntry[] = [
  {
    id: "m-agent",
    scope: "agent",
    key: "deploy.region",
    summary: "eu-west-2",
    content: "eu-west-2",
    tags: ["ops"],
    updatedAt: "2026-12-17T00:00:00Z",
  },
  {
    id: "m-user",
    scope: "user",
    key: "pref.tz",
    summary: "UTC",
    content: "UTC",
    tags: ["tz"],
    updatedAt: "2026-12-17T00:05:00Z",
  },
];

const SAMPLE_SESSIONS: SessionMetadata[] = [
  {
    id: "sess-1",
    title: "Release Audit",
    platform: "ws",
    provider: "gateway",
    model: "hermes",
    cwd: "/workspace",
    usage: { input_tokens: 100, output_tokens: 50 },
    message_count: 2,
    created_at: "2026-12-17T00:00:00Z",
    updated_at: "2026-12-17T00:05:00Z",
  },
];

function openTab(pattern: RegExp): void {
  const tab = screen.getByRole("tab", { name: pattern });
  fireEvent.mouseDown(tab);
  fireEvent.click(tab);
}

describe("OperationsView admin parity", () => {
  it("renders counts-only pairing status, supports memory CRUD/filter, and shows disabled 404 state", async () => {
    const onRefreshMemory = vi.fn();
    const onUpsertMemory = vi.fn(async () => ({
      id: "m-new",
      scope: "user" as const,
      key: "note.env",
      content: "production",
      tags: ["ops", "prod"],
      updated_at: "2026-12-17T01:00:00Z",
    }));
    const onDeleteMemory = vi.fn(async () => true);

    const { rerender } = renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[SAMPLE_JOB]}
        gatewayStatus={{ status: "ok", version: "0.2.0", session_count: 4, job_count: 1 }}
        kanban={[]}
        memory={SAMPLE_MEMORY}
        onDeleteMemory={onDeleteMemory}
        onRefresh={vi.fn()}
        onRefreshMemory={onRefreshMemory}
        onUpsertMemory={onUpsertMemory}
        pairingStatus={{ tracked_senders: 3, locked: true }}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    expect(screen.getByText("Tracked senders: 3")).toBeInTheDocument();
    expect(screen.getByText("Pairing: Locked")).toBeInTheDocument();
    expect(screen.getByText("Status: 4 sessions · 1 jobs")).toBeInTheDocument();

    openTab(/Memory \(2\)/i);
    expect(screen.getByText("deploy.region")).toBeInTheDocument();
    expect(screen.getByText("pref.tz")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^User$/i }));
    expect(onRefreshMemory).toHaveBeenCalledWith("user");
    expect(screen.queryByText("deploy.region")).not.toBeInTheDocument();
    expect(screen.getByText("pref.tz")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^All$/i }));
    fireEvent.click(screen.getByRole("button", { name: /Add memory/i }));
    fireEvent.change(screen.getByLabelText(/^Scope$/i), { target: { value: "user" } });
    fireEvent.change(screen.getByLabelText(/^Key$/i), { target: { value: "note.env" } });
    fireEvent.change(screen.getByLabelText(/^Content$/i), { target: { value: "production" } });
    fireEvent.change(screen.getByLabelText(/Tags/i), { target: { value: "ops, prod" } });
    fireEvent.click(screen.getByRole("button", { name: /Save memory/i }));

    await waitFor(() => {
      expect(onUpsertMemory).toHaveBeenCalledWith({
        scope: "user",
        key: "note.env",
        content: "production",
        tags: ["ops", "prod"],
      });
    });

    // Two-step inline delete (no window.confirm)
    const confirmSpy = vi.spyOn(window, "confirm");
    fireEvent.click(screen.getByRole("button", { name: /Delete memory deploy\.region/i }));
    expect(onDeleteMemory).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /Confirm delete memory deploy\.region/i }));
    await waitFor(() => {
      expect(onDeleteMemory).toHaveBeenCalledWith("agent", "deploy.region");
    });
    expect(confirmSpy).not.toHaveBeenCalled();
    confirmSpy.mockRestore();

    // Graceful 404 disabled state
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        memoryDisabled={true}
        onRefresh={vi.fn()}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/Memory storage is disabled on this gateway/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Add memory/i })).toBeDisabled();
  });

  it("supports cron pause/resume, expandable runs preview, creation, two-step delete, and 409 lock banner", async () => {
    const onCreateJob = vi.fn(async () => ({ ...SAMPLE_JOB, id: "job-2", name: "Hourly" }));
    const onPauseJob = vi.fn(async () => ({ id: "job-1", enabled: false }));
    const onResumeJob = vi.fn(async () => ({ id: "job-1", enabled: true }));
    const onDeleteJob = vi.fn(async () => true);
    const onLoadJobRuns = vi.fn(async () => [
      {
        id: 11,
        job_id: "job-1",
        started_at: "2026-12-17T02:00:00Z",
        finished_at: "2026-12-17T02:00:01Z",
        status: "success",
        summary: "Healthy",
      },
    ]);

    const { rerender } = renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[SAMPLE_JOB]}
        kanban={[]}
        memory={[]}
        onCreateJob={onCreateJob}
        onDeleteJob={onDeleteJob}
        onLoadJobRuns={onLoadJobRuns}
        onPauseJob={onPauseJob}
        onRefresh={vi.fn()}
        onResumeJob={onResumeJob}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    openTab(/Cron \(1\)/i);

    // Pause
    fireEvent.click(screen.getByRole("button", { name: /Pause job Nightly Health Sweep/i }));
    await waitFor(() => expect(onPauseJob).toHaveBeenCalledWith("job-1"));

    // Expand runs
    fireEvent.click(screen.getByRole("button", { name: /Runs for job Nightly Health Sweep/i }));
    await waitFor(() => expect(screen.getByText("Healthy")).toBeInTheDocument());
    expect(onLoadJobRuns).toHaveBeenCalledWith("job-1");

    // Two-step delete
    fireEvent.click(screen.getByRole("button", { name: /Delete job Nightly Health Sweep/i }));
    expect(onDeleteJob).not.toHaveBeenCalled();
    fireEvent.click(
      screen.getByRole("button", { name: /Confirm delete job Nightly Health Sweep/i }),
    );
    await waitFor(() => expect(onDeleteJob).toHaveBeenCalledWith("job-1"));

    // New Job form
    fireEvent.click(screen.getByRole("button", { name: /New Job/i }));
    fireEvent.change(screen.getByLabelText(/^Name$/i), { target: { value: "Hourly" } });
    fireEvent.change(screen.getByLabelText(/^Schedule$/i), { target: { value: "0 * * * *" } });
    fireEvent.change(screen.getByLabelText(/^Prompt$/i), { target: { value: "Ping" } });
    fireEvent.click(screen.getByLabelText(/^Enabled$/i));
    fireEvent.click(screen.getByRole("button", { name: /Create Job/i }));
    await waitFor(() => {
      expect(onCreateJob).toHaveBeenCalledWith({
        name: "Hourly",
        schedule: "0 * * * *",
        prompt: "Ping",
        enabled: false,
      });
    });

    // Resume when paused + managed lock disables mutations, displays warning banner,
    // and still displays a distinct non-lock inline error alongside it.
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[{ ...SAMPLE_JOB, enabled: false }]}
        error="Failed to load memory entries"
        kanban={[]}
        managedLocked={true}
        managedLockMessage="installation is managed; write refused"
        memory={[]}
        onCreateJob={onCreateJob}
        onDeleteJob={onDeleteJob}
        onResumeJob={onResumeJob}
        onRefresh={vi.fn()}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/Managed installation \(read-only\)/i)).toBeInTheDocument();
    expect(screen.getByText("installation is managed; write refused")).toBeInTheDocument();
    expect(screen.getByText("Failed to load memory entries")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Resume job Nightly Health Sweep/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Delete job Nightly Health Sweep/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /New Job/i })).toBeDisabled();
  });

  it("clears pending delete confirmations when switching Operations sub-tabs", () => {
    renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[SAMPLE_JOB]}
        kanban={[]}
        memory={SAMPLE_MEMORY}
        onDeleteJob={vi.fn(async () => true)}
        onDeleteMemory={vi.fn(async () => true)}
        onRefresh={vi.fn()}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    openTab(/Cron \(1\)/i);
    fireEvent.click(screen.getByRole("button", { name: /Delete job Nightly Health Sweep/i }));
    expect(
      screen.getByRole("button", { name: /Confirm delete job Nightly Health Sweep/i }),
    ).toBeInTheDocument();

    openTab(/Memory \(2\)/i);
    fireEvent.click(screen.getByRole("button", { name: /Delete memory deploy\.region/i }));
    expect(
      screen.getByRole("button", { name: /Confirm delete memory deploy\.region/i }),
    ).toBeInTheDocument();

    openTab(/Cron \(1\)/i);
    expect(
      screen.queryByRole("button", { name: /Confirm delete job Nightly Health Sweep/i }),
    ).not.toBeInTheDocument();

    openTab(/Memory \(2\)/i);
    expect(
      screen.queryByRole("button", { name: /Confirm delete memory deploy\.region/i }),
    ).not.toBeInTheDocument();
  });

  it("supports session fork and two-step delete, disables when offline/locked, and passes a11y audit", async () => {
    const onForkSession = vi.fn(async () => SAMPLE_SESSIONS[0]);
    const onDeleteSession = vi.fn(async () => true);

    const { container, rerender } = renderWithProviders(
      <SessionsView
        activeSessionId="sess-1"
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCreateSession={vi.fn()}
        onDeleteSession={onDeleteSession}
        onForkSession={onForkSession}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        sessions={SAMPLE_SESSIONS}
      />,
    );

    await expectNoA11yViolations(container);

    fireEvent.click(screen.getByRole("button", { name: /Fork session Release Audit/i }));
    await waitFor(() => expect(onForkSession).toHaveBeenCalledWith("sess-1"));

    fireEvent.click(screen.getByRole("button", { name: /Delete session Release Audit/i }));
    expect(onDeleteSession).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /Confirm delete session Release Audit/i }));
    await waitFor(() => expect(onDeleteSession).toHaveBeenCalledWith("sess-1"));

    rerender(
      <SessionsView
        activeSessionId="sess-1"
        connectionState="disconnected"
        error="Network offline"
        loadingHistory={false}
        loadingSessions={false}
        managedLocked={true}
        managedLockMessage="installation is managed; write refused"
        messages={[]}
        onCreateSession={vi.fn()}
        onDeleteSession={onDeleteSession}
        onForkSession={onForkSession}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        sessions={SAMPLE_SESSIONS}
      />,
    );

    expect(screen.getByText(/Managed installation \(read-only\)/i)).toBeInTheDocument();
    expect(screen.getByText("Network offline")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Fork session Release Audit/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Delete session Release Audit/i })).toBeDisabled();
  });

  it("passes a11y audit on OperationsView memory and cron admin controls", async () => {
    const { container } = renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[SAMPLE_JOB]}
        kanban={[]}
        managedLocked={false}
        memory={SAMPLE_MEMORY}
        onCreateJob={vi.fn(async () => SAMPLE_JOB)}
        onDeleteJob={vi.fn(async () => true)}
        onDeleteMemory={vi.fn(async () => true)}
        onLoadJobRuns={vi.fn(async () => [])}
        onPauseJob={vi.fn(async () => ({ id: "job-1", enabled: false }))}
        onRefresh={vi.fn()}
        onRefreshMemory={vi.fn()}
        onResumeJob={vi.fn(async () => ({ id: "job-1", enabled: true }))}
        onUpsertMemory={vi.fn(async () => null)}
        pairingStatus={{ tracked_senders: 2, locked: false }}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    openTab(/Memory \(2\)/i);
    fireEvent.click(screen.getByRole("button", { name: /Add memory/i }));
    await expectNoA11yViolations(container);

    openTab(/Cron \(1\)/i);
    fireEvent.click(screen.getByRole("button", { name: /New Job/i }));
    await expectNoA11yViolations(container);

    openTab(/^Config$/i);
    await expectNoA11yViolations(container);
  });

  it("supports Run now, memory search submit/clear, and read-only Gateway Config display", async () => {
    const onRunJob = vi.fn(async () => ({
      id: 99,
      job_id: "job-1",
      started_at: "2026-12-17T02:30:00Z",
      finished_at: "2026-12-17T02:30:01Z",
      status: "success",
      summary: "Manual trigger passed",
    }));
    const onSearchMemory = vi.fn(async () => true);
    const onRefreshMemory = vi.fn(async () => {});

    const sampleConfig = {
      bind: "0.0.0.0",
      port: 9090,
      enable_openai_api: true,
      allow_from_count: 3,
      allow_admin_from_count: 1,
      whatsapp_configured: true,
      msgraph_configured: false,
      memory_enabled: true,
      memory_max_entries: 1000,
      cron_max_concurrency: 8,
      cron_job_timeout_secs: 300,
      managed_locked: false,
    };

    const { rerender } = renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[SAMPLE_JOB]}
        gatewayConfig={sampleConfig}
        kanban={[]}
        memory={SAMPLE_MEMORY}
        onRefresh={vi.fn()}
        onRefreshMemory={onRefreshMemory}
        onRunJob={onRunJob}
        onSearchMemory={onSearchMemory}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    // Run now invokes onRunJob and expands the returned run summary
    openTab(/Cron \(1\)/i);
    fireEvent.click(screen.getByRole("button", { name: /Run job Nightly Health Sweep now/i }));
    await waitFor(() => expect(screen.getByText("Manual trigger passed")).toBeInTheDocument());
    expect(onRunJob).toHaveBeenCalledWith("job-1");

    // Memory search rejects >256 UTF-8 bytes without calling handler, submits valid query, and clears
    openTab(/Memory \(2\)/i);
    const searchInput = screen.getByLabelText(/Search memory/i);
    fireEvent.change(searchInput, { target: { value: "é".repeat(129) } });
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }));
    expect(screen.getByText(/at most 256 UTF-8 bytes/i)).toBeInTheDocument();
    expect(onSearchMemory).not.toHaveBeenCalled();

    fireEvent.change(searchInput, { target: { value: "  deploy  " } });
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }));
    await waitFor(() => expect(onSearchMemory).toHaveBeenCalledWith("deploy", undefined));

    fireEvent.click(screen.getByRole("button", { name: /Clear memory search/i }));
    expect(searchInput).toHaveValue("");
    expect(onRefreshMemory).toHaveBeenCalledWith(undefined);

    // Read-only Config tab displays all 12 non-secret fields
    openTab(/^Config$/i);
    expect(screen.getByText("Gateway Config")).toBeInTheDocument();
    expect(screen.getByText("0.0.0.0")).toBeInTheDocument();
    expect(screen.getByText("9090")).toBeInTheDocument();
    expect(screen.getByText("1000")).toBeInTheDocument();
    expect(screen.getByText("300s")).toBeInTheDocument();
    expect(screen.getByText("Unlocked")).toBeInTheDocument();
    for (const field of [
      "bind",
      "port",
      "enable_openai_api",
      "allow_from_count",
      "allow_admin_from_count",
      "whatsapp_configured",
      "msgraph_configured",
      "memory_enabled",
      "memory_max_entries",
      "cron_max_concurrency",
      "cron_job_timeout_secs",
      "managed_locked",
    ]) {
      expect(screen.getByText(`(${field})`)).toBeInTheDocument();
    }

    // Disconnected renders fallback note and dashes
    rerender(
      <OperationsView
        connectionState="disconnected"
        cronJobs={[]}
        gatewayConfig={null}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        skills={null}
        tools={[]}
        usingOfflineCatalog={true}
      />,
    );
    expect(
      screen.getByText(
        /Connect to a live Hermes gateway to inspect read-only runtime configuration/i,
      ),
    ).toBeInTheDocument();
    expect(screen.getAllByText("—")).toHaveLength(12);
  });

  it("does not update activeSearchQuery when searchMemory fails or is superseded by a scope switch", async () => {
    let resolvePending!: (ok: boolean) => void;
    const pendingSearch = new Promise<boolean>((resolve) => {
      resolvePending = resolve;
    });
    const onSearchMemory = vi
      .fn<() => Promise<boolean>>()
      .mockResolvedValueOnce(false)
      .mockReturnValueOnce(pendingSearch);
    const onRefreshMemory = vi.fn(async () => {});

    renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshMemory={onRefreshMemory}
        onSearchMemory={onSearchMemory}
        skills={null}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    openTab(/Memory \(0\)/i);
    const searchInput = screen.getByLabelText(/Search memory/i);

    // Rejected search (returns false) must not switch empty-state label to activeSearchQuery
    fireEvent.change(searchInput, { target: { value: "rejected-term" } });
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }));
    await waitFor(() => expect(onSearchMemory).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.getByRole("button", { name: /^Search$/i })).toBeEnabled());
    expect(
      screen.queryByText(/No memory records matched "rejected-term"/i),
    ).not.toBeInTheDocument();
    expect(screen.getByText(/No memory records indexed for this scope yet/i)).toBeInTheDocument();

    // Switching scope while a search is in flight cancels the pending search's activeSearchQuery update
    fireEvent.change(searchInput, { target: { value: "stale-term" } });
    fireEvent.click(screen.getByRole("button", { name: /^Search$/i }));
    await waitFor(() => expect(onSearchMemory).toHaveBeenCalledTimes(2));

    fireEvent.click(screen.getByRole("button", { name: /^Agent$/i }));
    expect(onRefreshMemory).toHaveBeenCalledWith("agent");

    resolvePending(true);
    await waitFor(() => expect(screen.getByRole("button", { name: /^Search$/i })).toBeEnabled());
    expect(screen.queryByText(/No memory records matched "stale-term"/i)).not.toBeInTheDocument();
    expect(screen.getByText(/No memory records indexed for this scope yet/i)).toBeInTheDocument();
  });

  it("renders Toolsets tab counts, pills, empty/loading/error states, refresh, and passes a11y audit", async () => {
    const onRefreshToolsets = vi.fn(async () => true);
    const { container, rerender } = renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshToolsets={onRefreshToolsets}
        skills={null}
        tools={[]}
        toolsets={{
          toolsets: [
            { name: "core", tool_count: 2, tools: ["read_file", "search"] },
            { name: "opaque", tool_count: 3, tools: [] },
          ],
          count: 2,
          total_tools: 5,
        }}
        toolsetsError={null}
        toolsetsLoading={false}
        usingOfflineCatalog={false}
      />,
    );

    openTab(/Toolsets \(2\)/i);
    expect(screen.getByText("2 toolsets")).toBeInTheDocument();
    expect(screen.getByText("5 total tools")).toBeInTheDocument();
    expect(screen.getByText("core")).toBeInTheDocument();
    expect(screen.getByText("read_file")).toBeInTheDocument();
    expect(screen.getByText("search")).toBeInTheDocument();
    expect(screen.getByText("opaque")).toBeInTheDocument();
    expect(screen.getByText("No tool names enumerated")).toBeInTheDocument();
    await expectNoA11yViolations(container);

    fireEvent.click(screen.getByRole("button", { name: /Refresh toolsets/i }));
    await waitFor(() => expect(onRefreshToolsets).toHaveBeenCalledTimes(1));

    // Empty toolsets state
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshToolsets={onRefreshToolsets}
        skills={null}
        tools={[]}
        toolsets={{ toolsets: [], count: 0, total_tools: 0 }}
        toolsetsError={null}
        toolsetsLoading={false}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/No toolsets are registered on this gateway/i)).toBeInTheDocument();

    // Error state shows alert and hides generic unavailable fallback
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshToolsets={onRefreshToolsets}
        skills={null}
        tools={[]}
        toolsets={null}
        toolsetsError="Gateway request failed (503)"
        toolsetsLoading={false}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText("Gateway request failed (503)")).toBeInTheDocument();
    expect(
      screen.queryByText(/Toolset catalog is unavailable on this server/i),
    ).not.toBeInTheDocument();

    // Loading state
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshToolsets={onRefreshToolsets}
        skills={null}
        tools={[]}
        toolsets={null}
        toolsetsError={null}
        toolsetsLoading={true}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/Loading toolsets/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Refresh toolsets/i })).toBeDisabled();

    // Disconnected state
    rerender(
      <OperationsView
        connectionState="disconnected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshToolsets={onRefreshToolsets}
        skills={null}
        tools={[]}
        toolsets={null}
        toolsetsError={null}
        toolsetsLoading={false}
        usingOfflineCatalog={true}
      />,
    );
    expect(
      screen.getByText(/Gateway is disconnected\. Connect to load live toolsets/i),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Refresh toolsets/i })).toBeDisabled();
  });

  it("supports SessionsView active model switcher, disables when managedLocked, and passes a11y audit", async () => {
    const [baseSession] = SAMPLE_SESSIONS;
    if (!baseSession) {
      throw new Error("missing sample session fixture");
    }
    const secondSession: SessionMetadata = {
      ...baseSession,
      id: "sess-2",
      title: "Second Session",
    };
    const localSession: SessionMetadata = {
      ...baseSession,
      id: "local-draft-1",
      title: "Local Draft",
    };
    const allSessions: SessionMetadata[] = [baseSession, secondSession, localSession];
    const onSwitchSessionModel = vi.fn(async (sessionId: string, model: string) => ({
      session_id: sessionId,
      model,
      scope: "agent",
    }));
    const { container, rerender } = renderWithProviders(
      <SessionsView
        activeSessionId="sess-1"
        availableModels={["hermes", "claude-sonnet-4"]}
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onSwitchSessionModel={onSwitchSessionModel}
        selectedModel="hermes"
        sessions={allSessions}
      />,
    );

    const input = screen.getByLabelText(/Active model/i) as HTMLInputElement;
    const submit = screen.getByRole("button", { name: /Switch model/i });
    expect(input).toHaveValue("hermes");
    expect(input).toHaveAttribute("maxlength", "128");
    expect(screen.getByText(/shared agent/i)).toBeInTheDocument();
    expect(screen.getByText(/scope: "agent"/i)).toBeInTheDocument();
    await expectNoA11yViolations(container);

    // Client-side validation rejects internal whitespace and >128 UTF-8 bytes
    fireEvent.change(input, { target: { value: "bad model" } });
    fireEvent.click(submit);
    expect(screen.getByRole("alert")).toHaveTextContent(/whitespace/i);
    fireEvent.change(input, { target: { value: "é".repeat(128) } });
    fireEvent.click(submit);
    expect(screen.getByRole("alert")).toHaveTextContent(/128 UTF-8 bytes/i);
    expect(onSwitchSessionModel).not.toHaveBeenCalled();

    // Valid submission calls handler with trimmed value and renders status
    fireEvent.change(input, { target: { value: "  claude-sonnet-4  " } });
    fireEvent.click(submit);
    await waitFor(() =>
      expect(onSwitchSessionModel).toHaveBeenCalledWith("sess-1", "claude-sonnet-4"),
    );
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/claude-sonnet-4/i));
    await expectNoA11yViolations(container);

    // Server-redacted model and server-returned scope override raw user-typed value
    onSwitchSessionModel.mockResolvedValueOnce({
      session_id: "sess-1",
      model: "[REDACTED]",
      scope: "custom",
    });
    fireEvent.change(input, { target: { value: "sk-secret-model" } });
    fireEvent.click(submit);
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent(
        'Active model switched to [REDACTED] (scope: "custom").',
      ),
    );
    expect(input).toHaveValue("[REDACTED]");
    expect(container.textContent).not.toContain("sk-secret-model");

    // Switching sessions clears draft and feedback
    fireEvent.change(input, { target: { value: "unsaved-draft" } });
    rerender(
      <SessionsView
        activeSessionId="sess-2"
        availableModels={["hermes", "claude-sonnet-4"]}
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onSwitchSessionModel={onSwitchSessionModel}
        selectedModel="claude-sonnet-4"
        sessions={allSessions}
      />,
    );
    expect(input).toHaveValue("claude-sonnet-4");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();

    // Managed lock resets rejected draft and disables input and submit button
    fireEvent.change(input, { target: { value: "rejected-draft" } });
    rerender(
      <SessionsView
        activeSessionId="sess-2"
        availableModels={["hermes", "claude-sonnet-4"]}
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        managedLocked={true}
        managedLockMessage="Gateway is managed (read-only)."
        messages={[]}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onSwitchSessionModel={onSwitchSessionModel}
        selectedModel="claude-sonnet-4"
        sessions={allSessions}
      />,
    );
    expect(input).toBeDisabled();
    expect(input).toHaveValue("claude-sonnet-4");
    expect(screen.getByRole("button", { name: /Switch model/i })).toBeDisabled();

    // Unsaved local-* draft session disables switcher
    rerender(
      <SessionsView
        activeSessionId="local-draft-1"
        availableModels={["hermes", "claude-sonnet-4"]}
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        managedLocked={false}
        messages={[]}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onSwitchSessionModel={onSwitchSessionModel}
        selectedModel="claude-sonnet-4"
        sessions={allSessions}
      />,
    );
    expect(input).toBeDisabled();
    expect(screen.getByRole("button", { name: /Switch model/i })).toBeDisabled();
    expect(screen.getByText(/Unavailable for unsaved local drafts/i)).toBeInTheDocument();
  });

  it("renders Skills tab counts, categories, filter, all states, refresh, and passes a11y audit", async () => {
    const onRefreshSkills = vi.fn(async () => true);
    const populatedSkills = {
      skills: [
        { name: "arxiv-search", description: "Search preprints", category: "research" },
        { name: "scratchpad", description: "   ", category: null },
        { name: "deploy-audit", description: "Check cluster rollout", category: "ops" },
      ],
      count: 3,
    };
    const { container, rerender } = renderWithProviders(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={populatedSkills}
        skillsError={null}
        skillsLoading={false}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );

    openTab(/Skills \(3\)/i);
    expect(screen.getByText("3 skills")).toBeInTheDocument();
    expect(screen.getByText("arxiv-search")).toBeInTheDocument();
    expect(screen.getByText("research")).toBeInTheDocument();
    expect(screen.getByText("Search preprints")).toBeInTheDocument();
    expect(screen.getByText("scratchpad")).toBeInTheDocument();
    expect(screen.getByText("No description")).toBeInTheDocument();
    expect(screen.getByText("deploy-audit")).toBeInTheDocument();
    expect(screen.getByText("ops")).toBeInTheDocument();
    await expectNoA11yViolations(container);

    // Client-side case-insensitive filter across category, description, and name
    const filterInput = screen.getByLabelText(/Filter skills/i);
    fireEvent.change(filterInput, { target: { value: "RESEARCH" } });
    expect(screen.getByText("1 matching")).toBeInTheDocument();
    expect(screen.getByText("arxiv-search")).toBeInTheDocument();
    expect(screen.queryByText("scratchpad")).not.toBeInTheDocument();

    fireEvent.change(filterInput, { target: { value: "rollout" } });
    expect(screen.getByText("deploy-audit")).toBeInTheDocument();
    expect(screen.queryByText("arxiv-search")).not.toBeInTheDocument();

    // No-matches state + Clear button
    fireEvent.change(filterInput, { target: { value: "does-not-exist" } });
    expect(screen.getByText("0 matching")).toBeInTheDocument();
    expect(screen.getByText(/No skills match your filter/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Clear skill filter/i }));
    expect(filterInput).toHaveValue("");
    expect(screen.getByText("arxiv-search")).toBeInTheDocument();

    // Refresh click invokes onRefreshSkills
    fireEvent.click(screen.getByRole("button", { name: /Refresh skills/i }));
    await waitFor(() => expect(onRefreshSkills).toHaveBeenCalledTimes(1));

    // Set a filter query before disconnecting so we can assert it resets on reconnect
    fireEvent.change(filterInput, { target: { value: "arxiv" } });

    // Empty state
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={{ skills: [], count: 0 }}
        skillsError={null}
        skillsLoading={false}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/No skills are registered on this gateway/i)).toBeInTheDocument();

    // Error state hides generic unavailable fallback
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={null}
        skillsError="Gateway request failed (503)"
        skillsLoading={false}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText("Gateway request failed (503)")).toBeInTheDocument();
    expect(
      screen.queryByText(/Skill catalog is unavailable on this server/i),
    ).not.toBeInTheDocument();

    // Unavailable state (null skills, no error, not loading)
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={null}
        skillsError={null}
        skillsLoading={false}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/Skill catalog is unavailable on this server/i)).toBeInTheDocument();

    // Loading state
    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={null}
        skillsError={null}
        skillsLoading={true}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByText(/Loading skills/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Refresh skills/i })).toBeDisabled();

    // Disconnected state resets filter query
    rerender(
      <OperationsView
        connectionState="disconnected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={null}
        skillsError={null}
        skillsLoading={false}
        tools={[]}
        usingOfflineCatalog={true}
      />,
    );
    expect(
      screen.getByText(/Gateway is disconnected\. Connect to load live skills/i),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Refresh skills/i })).toBeDisabled();

    rerender(
      <OperationsView
        connectionState="connected"
        cronJobs={[]}
        kanban={[]}
        memory={[]}
        onRefresh={vi.fn()}
        onRefreshSkills={onRefreshSkills}
        skills={populatedSkills}
        skillsError={null}
        skillsLoading={false}
        tools={[]}
        usingOfflineCatalog={false}
      />,
    );
    expect(screen.getByLabelText(/Filter skills/i)).toHaveValue("");
  });

  it("supports SessionsView Compact and two-step Undo confirmation, disabled states, resets, and passes a11y audit", async () => {
    const [baseSession] = SAMPLE_SESSIONS;
    if (!baseSession) {
      throw new Error("missing sample session fixture");
    }
    const secondSession: SessionMetadata = {
      ...baseSession,
      id: "sess-2",
      title: "Second Session",
    };
    const localSession: SessionMetadata = {
      ...baseSession,
      id: "local-draft-1",
      title: "Local Draft",
    };
    const allSessions: SessionMetadata[] = [baseSession, secondSession, localSession];
    const onCompactSession = vi.fn(async (_sessionId: string) => ({
      session_id: "sess-1",
      compressed: true,
      before_messages: 24,
      after_messages: 8,
    }));
    const onUndoSession = vi.fn(async (_sessionId: string) => ({
      session_id: "sess-1",
      restored: true,
      turn: 3 as number | null,
    }));

    const { container, rerender } = renderWithProviders(
      <SessionsView
        activeSessionId="sess-1"
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCompactSession={onCompactSession}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onUndoSession={onUndoSession}
        sessions={allSessions}
      />,
    );

    await expectNoA11yViolations(container);

    // Compact: compressed true & false
    fireEvent.click(screen.getByRole("button", { name: /Compact session Release Audit/i }));
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Compacted: 24 → 8 messages"),
    );
    expect(onCompactSession).toHaveBeenCalledWith("sess-1");

    onCompactSession.mockResolvedValueOnce({
      session_id: "sess-1",
      compressed: false,
      before_messages: 4,
      after_messages: 4,
    });
    fireEvent.click(screen.getByRole("button", { name: /Compact session Release Audit/i }));
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Already compact (4 messages)"),
    );

    // Undo two-step: Cancel aborts without calling handler; a11y audit with confirmation open
    fireEvent.click(screen.getByRole("button", { name: /Undo session Release Audit/i }));
    expect(onUndoSession).not.toHaveBeenCalled();
    expect(
      screen.getByRole("button", { name: /Confirm undo session Release Audit/i }),
    ).toBeInTheDocument();
    await expectNoA11yViolations(container);

    fireEvent.click(screen.getByRole("button", { name: /Cancel undo for session Release Audit/i }));
    expect(onUndoSession).not.toHaveBeenCalled();
    expect(
      screen.queryByRole("button", { name: /Confirm undo session Release Audit/i }),
    ).not.toBeInTheDocument();

    // Undo confirm: restored true & false
    fireEvent.click(screen.getByRole("button", { name: /Undo session Release Audit/i }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm undo session Release Audit/i }));
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Restored checkpoint at turn 3"),
    );
    expect(onUndoSession).toHaveBeenCalledWith("sess-1");

    onUndoSession.mockResolvedValueOnce({
      session_id: "sess-1",
      restored: false,
      turn: null,
    });
    fireEvent.click(screen.getByRole("button", { name: /Undo session Release Audit/i }));
    fireEvent.click(screen.getByRole("button", { name: /Confirm undo session Release Audit/i }));
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("No checkpoints available to restore"),
    );

    // Session switch clears feedback and open Undo confirmation
    fireEvent.click(screen.getByRole("button", { name: /Undo session Release Audit/i }));
    expect(
      screen.getByRole("button", { name: /Confirm undo session Release Audit/i }),
    ).toBeInTheDocument();
    rerender(
      <SessionsView
        activeSessionId="sess-2"
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCompactSession={onCompactSession}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onUndoSession={onUndoSession}
        sessions={allSessions}
      />,
    );
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Confirm undo/i })).not.toBeInTheDocument();

    // Open Undo on sess-2, then disconnect clears confirmation & disables both buttons
    fireEvent.click(screen.getByRole("button", { name: /Undo session Second Session/i }));
    rerender(
      <SessionsView
        activeSessionId="sess-2"
        connectionState="disconnected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCompactSession={onCompactSession}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onUndoSession={onUndoSession}
        sessions={allSessions}
      />,
    );
    expect(screen.queryByRole("button", { name: /Confirm undo/i })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Compact session Second Session/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Undo session Second Session/i })).toBeDisabled();

    // managedLocked disables both
    rerender(
      <SessionsView
        activeSessionId="sess-2"
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        managedLocked={true}
        managedLockMessage="installation is managed; write refused"
        messages={[]}
        onCompactSession={onCompactSession}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onUndoSession={onUndoSession}
        sessions={allSessions}
      />,
    );
    expect(screen.getByRole("button", { name: /Compact session Second Session/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Undo session Second Session/i })).toBeDisabled();

    // Pending disables both
    rerender(
      <SessionsView
        activeSessionId="sess-2"
        compactingSessionId="sess-2"
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCompactSession={onCompactSession}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onUndoSession={onUndoSession}
        sessionActionPending={true}
        sessions={allSessions}
      />,
    );
    expect(screen.getByRole("button", { name: /Compact session Second Session/i })).toBeDisabled();
    expect(
      screen.getByRole("button", { name: /Compact session Second Session/i }),
    ).toHaveTextContent("Compacting…");
    expect(screen.getByRole("button", { name: /Undo session Second Session/i })).toBeDisabled();

    // Local draft disables both
    rerender(
      <SessionsView
        activeSessionId="local-draft-1"
        connectionState="connected"
        loadingHistory={false}
        loadingSessions={false}
        messages={[]}
        onCompactSession={onCompactSession}
        onCreateSession={vi.fn()}
        onOpenInChat={vi.fn()}
        onRefresh={vi.fn()}
        onSelectSession={vi.fn()}
        onUndoSession={onUndoSession}
        sessions={allSessions}
      />,
    );
    expect(screen.getByRole("button", { name: /Compact session Local Draft/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Undo session Local Draft/i })).toBeDisabled();
  });
});
