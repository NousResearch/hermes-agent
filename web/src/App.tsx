import { MadronisLogoMark } from "@madronis/icons";
import { Alert, Badge } from "@madronis/react";
import { History, Layers, Menu, MessageSquare, Settings, X } from "lucide-react";
import type React from "react";
import { useState } from "react";
import type { HermesGatewayClient } from "@/api/gatewayClient";
import { ApprovalModal } from "@/components/ApprovalModal";
import { ConnectionStatusBadge } from "@/components/ConnectionStatusBadge";
import { useGatewayDashboard } from "@/state/useGatewayDashboard";
import { ThemeToggle } from "@/theme/ThemeToggle";
import { ChatView } from "@/views/ChatView";
import { OperationsView } from "@/views/OperationsView";
import { SessionsView } from "@/views/SessionsView";
import { SettingsView } from "@/views/SettingsView";

export type DashboardTab = "chat" | "sessions" | "operations" | "settings";

export interface AppProps {
  client?: HermesGatewayClient;
  autoConnect?: boolean;
  initialTab?: DashboardTab;
}

const NAV_ITEMS: ReadonlyArray<{
  id: DashboardTab;
  label: string;
  description: string;
  Icon: typeof MessageSquare;
}> = [
  {
    id: "chat",
    label: "Chat & Stream",
    description: "Live turns, reasoning & tools",
    Icon: MessageSquare,
  },
  {
    id: "sessions",
    label: "Sessions",
    description: "Persisted transcripts",
    Icon: History,
  },
  {
    id: "operations",
    label: "Operations",
    description: "Tools, skills, memory, cron & kanban",
    Icon: Layers,
  },
  {
    id: "settings",
    label: "Settings",
    description: "Gateway URL, token & theme",
    Icon: Settings,
  },
];

export function App({
  client,
  autoConnect = true,
  initialTab = "chat",
}: AppProps): React.JSX.Element {
  const [activeTab, setActiveTab] = useState<DashboardTab>(initialTab);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const dashboard = useGatewayDashboard({ client, autoConnect });

  const selectTab = (tab: DashboardTab): void => {
    setActiveTab(tab);
    setMobileNavOpen(false);
  };

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-canvas text-content">
      {/* Responsive sidebar */}
      <aside
        aria-label="Primary dashboard navigation"
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-line-subtle bg-inset transition-transform md:static md:translate-x-0 ${
          mobileNavOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex items-center justify-between gap-2 border-b border-line-subtle px-4 py-3.5">
          <div className="flex items-center gap-2.5">
            <span
              aria-hidden="true"
              className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent text-accent-fg shadow-sm"
            >
              <MadronisLogoMark size={20} />
            </span>
            <div className="min-w-0">
              <h1 className="m-0 truncate text-sm font-bold tracking-tight text-content">
                Hermes <span className="text-accent-text">Dashboard</span>
              </h1>
              <p className="m-0 truncate text-[11px] text-content-muted">Pure-Rust Agent Runtime</p>
            </div>
          </div>

          <button
            aria-label="Close navigation menu"
            className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-line-subtle bg-surface text-content-secondary md:hidden"
            onClick={() => setMobileNavOpen(false)}
            type="button"
          >
            <X aria-hidden="true" className="h-4 w-4" />
          </button>
        </div>

        <nav aria-label="Dashboard views" className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map(({ id, label, description, Icon }) => {
            const active = activeTab === id;
            return (
              <button
                aria-current={active ? "page" : undefined}
                className={`flex w-full items-start gap-2.5 rounded-lg border px-3 py-2.5 text-left transition-colors ${
                  active
                    ? "border-accent bg-accent-tint text-content"
                    : "border-transparent text-content-secondary hover:border-line-subtle hover:bg-surface hover:text-content"
                }`}
                key={id}
                onClick={() => selectTab(id)}
                type="button"
              >
                <Icon
                  aria-hidden="true"
                  className={`mt-0.5 h-4 w-4 shrink-0 ${
                    active ? "text-accent-text" : "text-content-muted"
                  }`}
                />
                <span className="min-w-0 flex-1">
                  <span className="block text-xs font-semibold">{label}</span>
                  <span className="block truncate text-[11px] text-content-muted">
                    {description}
                  </span>
                </span>
                {id === "sessions" && dashboard.sessions.length > 0 ? (
                  <Badge tone="neutral">{dashboard.sessions.length}</Badge>
                ) : null}
              </button>
            );
          })}
        </nav>

        <div className="border-t border-line-subtle p-3 text-[11px] text-content-muted">
          <div className="flex items-center justify-between gap-2">
            <span>Protocol</span>
            <code className="text-accent-text">
              {dashboard.health?.protocol ?? "hermes-gateway-v1"}
            </code>
          </div>
          <div className="mt-1 flex items-center justify-between gap-2">
            <span>Sessions</span>
            <span className="tabular-nums text-content-secondary">{dashboard.sessions.length}</span>
          </div>
        </div>
      </aside>

      {mobileNavOpen ? (
        <button
          aria-label="Dismiss navigation drawer"
          className="fixed inset-0 z-30 border-0 bg-overlay-scrim p-0 md:hidden"
          onClick={() => setMobileNavOpen(false)}
          type="button"
        />
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-line-subtle bg-surface px-4 py-2.5">
          <div className="flex items-center gap-2.5">
            <button
              aria-label="Open navigation menu"
              className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-line-subtle bg-inset text-content-secondary md:hidden"
              onClick={() => setMobileNavOpen(true)}
              type="button"
            >
              <Menu aria-hidden="true" className="h-4 w-4" />
            </button>
            <ConnectionStatusBadge
              latencyMs={dashboard.latencyMs}
              state={dashboard.connectionState}
              version={dashboard.health?.version}
            />
          </div>

          <div className="flex items-center gap-2">
            {dashboard.pendingApproval ? (
              <Badge severity={dashboard.pendingApproval.risk}>Approval Pending</Badge>
            ) : null}
            <ThemeToggle />
          </div>
        </header>

        {dashboard.lastError && activeTab !== "sessions" && activeTab !== "operations" ? (
          <div className="px-4 pt-3">
            <Alert
              description={dashboard.lastError}
              onDismiss={dashboard.dismissError}
              tone="danger"
            />
          </div>
        ) : null}

        <main className="min-h-0 flex-1 overflow-hidden p-4">
          {activeTab === "chat" ? (
            <ChatView
              activeSessionId={dashboard.activeSessionId}
              availableModels={dashboard.availableModels}
              connectionState={dashboard.connectionState}
              isTurnRunning={dashboard.isTurnRunning}
              liveTools={dashboard.liveTools}
              loadingHistory={dashboard.loadingHistory}
              messages={dashboard.messages}
              onCancel={dashboard.cancelTurn}
              onChangeModel={dashboard.setSelectedModel}
              onChangeTransport={dashboard.setTransportMode}
              onCreateSession={() => void dashboard.createSession()}
              onSelectSession={(id) => void dashboard.selectSession(id)}
              onSend={dashboard.sendMessage}
              onSteer={dashboard.steerTurn}
              selectedModel={dashboard.selectedModel}
              sessions={dashboard.sessions}
              statusBanner={dashboard.statusBanner}
              streamReasoning={dashboard.streamReasoning}
              streamText={dashboard.streamText}
              subagents={dashboard.subagents}
              transportMode={dashboard.transportMode}
            />
          ) : activeTab === "sessions" ? (
            <SessionsView
              activeSessionId={dashboard.activeSessionId}
              availableModels={dashboard.availableModels}
              compactingSessionId={dashboard.compactingSessionId}
              connectionState={dashboard.connectionState}
              error={dashboard.lastError}
              loadingHistory={dashboard.loadingHistory}
              loadingSessions={dashboard.loadingSessions}
              managedLocked={dashboard.managedLocked}
              managedLockMessage={dashboard.managedLockMessage}
              messages={dashboard.messages}
              onCompactSession={dashboard.compactSession}
              onCreateSession={() => void dashboard.createSession()}
              onDeleteSession={dashboard.deleteSession}
              onDismissError={dashboard.dismissError}
              onForkSession={dashboard.forkSession}
              onOpenInChat={(id) => {
                void dashboard.selectSession(id);
                setActiveTab("chat");
              }}
              onRefresh={() => void dashboard.refreshSessions()}
              onSelectSession={(id) => void dashboard.selectSession(id)}
              onSwitchSessionModel={dashboard.switchSessionModel}
              onUndoSession={dashboard.undoSession}
              selectedModel={dashboard.selectedModel}
              sessionActionPending={dashboard.sessionActionPending}
              sessions={dashboard.sessions}
              undoingSessionId={dashboard.undoingSessionId}
            />
          ) : activeTab === "operations" ? (
            <OperationsView
              connectionState={dashboard.connectionState}
              cronJobs={dashboard.cronJobs}
              error={dashboard.lastError}
              gatewayConfig={dashboard.gatewayConfig}
              gatewayStatus={dashboard.gatewayStatus}
              kanban={dashboard.kanban}
              managedLocked={dashboard.managedLocked}
              managedLockMessage={dashboard.managedLockMessage}
              memory={dashboard.memory}
              memoryDisabled={dashboard.memoryDisabled}
              onCreateJob={dashboard.createJob}
              onDeleteJob={dashboard.deleteJob}
              onDeleteMemory={dashboard.deleteMemory}
              onDismissError={dashboard.dismissError}
              onLoadJobRuns={dashboard.getJobRuns}
              onPauseJob={dashboard.pauseJob}
              onRefresh={() => void dashboard.refreshOperations()}
              onRefreshMemory={dashboard.refreshMemory}
              onRefreshSkills={dashboard.refreshSkills}
              onRefreshToolsets={dashboard.refreshToolsets}
              onResumeJob={dashboard.resumeJob}
              onRunJob={dashboard.runJob}
              onSearchMemory={dashboard.searchMemory}
              onUpsertMemory={dashboard.upsertMemory}
              pairingStatus={dashboard.pairingStatus}
              skills={dashboard.skills}
              skillsError={dashboard.skillsError}
              skillsLoading={dashboard.skillsLoading}
              tools={dashboard.tools}
              toolsets={dashboard.toolsets}
              toolsetsError={dashboard.toolsetsError}
              toolsetsLoading={dashboard.toolsetsLoading}
              usingOfflineCatalog={dashboard.usingOfflineCatalog}
            />
          ) : (
            <SettingsView
              activeWsUrl={dashboard.activeWsUrl}
              bearerToken={dashboard.bearerToken}
              connectionState={dashboard.connectionState}
              gatewayUrl={dashboard.gatewayUrl}
              health={dashboard.health}
              latencyMs={dashboard.latencyMs}
              onClearToken={dashboard.clearBearerToken}
              onConnect={dashboard.connectGateway}
              onDisconnect={dashboard.disconnectGateway}
              onPingHealth={dashboard.pingHealth}
              onSaveConnection={dashboard.updateConnectionSettings}
              persistTokenInSession={dashboard.persistTokenInSession}
            />
          )}
        </main>
      </div>

      <ApprovalModal
        onRespond={(callId, choice) =>
          void dashboard.respondApproval(callId, choice, dashboard.pendingApproval?.sessionId)
        }
        pendingCount={dashboard.pendingApprovalCount}
        request={dashboard.pendingApproval}
        submitting={dashboard.respondingApproval}
      />
    </div>
  );
}
