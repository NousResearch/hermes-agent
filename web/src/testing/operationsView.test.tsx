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
        skills={[]}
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
        skills={[]}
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
        skills={[]}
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
        skills={[]}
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
        skills={[]}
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
        skills={[]}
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
  });
});
