import {
  Alert,
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "@madronis/react";
import {
  BookOpen,
  CalendarClock,
  Columns3,
  Database,
  RefreshCw,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import type React from "react";
import type {
  ConnectionState,
  CronJobRecord,
  KanbanCardItem,
  KanbanColumn,
  MemoryEntry,
  SkillDescriptor,
  ToolDescriptor,
} from "@/api/types";

export interface OperationsViewProps {
  connectionState: ConnectionState;
  usingOfflineCatalog: boolean;
  tools: ToolDescriptor[];
  skills: SkillDescriptor[];
  memory: MemoryEntry[];
  cronJobs: CronJobRecord[];
  kanban: KanbanCardItem[];
  onRefresh: () => void;
}

const KANBAN_COLUMNS: ReadonlyArray<{ id: KanbanColumn; label: string }> = [
  { id: "backlog", label: "Backlog" },
  { id: "in_progress", label: "In Progress" },
  { id: "review", label: "Review" },
  { id: "done", label: "Done" },
];

export function OperationsView({
  connectionState,
  usingOfflineCatalog,
  tools,
  skills,
  memory,
  cronJobs,
  kanban,
  onRefresh,
}: OperationsViewProps): React.JSX.Element {
  return (
    <div className="flex h-full min-h-0 flex-col gap-4">
      <Card surface="surface">
        <CardHeader className="flex flex-col gap-3 pb-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="m-0 text-base font-semibold tracking-tight text-content">
              Tools, Skills, Memory, Cron &amp; Kanban
            </h2>
            <p className="mt-1 mb-0 text-xs text-content-muted">
              Structured runtime inspector wired to Hermes gateway RPCs with safe offline catalog
              fallback.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Badge tone={connectionState === "connected" ? "ok" : "neutral"}>
              {connectionState === "connected" ? "Live RPC" : "Offline Preview"}
            </Badge>
            <Button
              leftIcon={<RefreshCw aria-hidden="true" className="h-3.5 w-3.5" />}
              onClick={onRefresh}
              size="sm"
              variant="secondary"
            >
              Sync RPC
            </Button>
          </div>
        </CardHeader>
      </Card>

      {usingOfflineCatalog ? (
        <Alert
          description={
            connectionState === "connected"
              ? "Cron jobs are synced live via cron.list; extended catalog cards display local workspace defaults until optional discovery RPCs are registered."
              : "Gateway is disconnected. Displaying structured offline preview states until a live gateway connection is established."
          }
          tone="info"
        />
      ) : null}

      <Tabs className="flex min-h-0 flex-1 flex-col" defaultValue="tools">
        <TabsList aria-label="Operations inspector sections">
          <TabsTrigger value="tools">
            <span className="inline-flex items-center gap-1.5">
              <Wrench aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Tools ({tools.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="skills">
            <span className="inline-flex items-center gap-1.5">
              <BookOpen aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Skills ({skills.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="memory">
            <span className="inline-flex items-center gap-1.5">
              <Database aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Memory ({memory.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="cron">
            <span className="inline-flex items-center gap-1.5">
              <CalendarClock aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Cron ({cronJobs.length})</span>
            </span>
          </TabsTrigger>
          <TabsTrigger value="kanban">
            <span className="inline-flex items-center gap-1.5">
              <Columns3 aria-hidden="true" className="h-3.5 w-3.5" />
              <span>Kanban ({kanban.length})</span>
            </span>
          </TabsTrigger>
        </TabsList>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="tools">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {tools.map((tool) => (
              <Card key={tool.name} surface="surface">
                <CardHeader className="pb-2">
                  <div className="flex items-start justify-between gap-2">
                    <CardTitle className="font-mono text-sm">{tool.name}</CardTitle>
                    <Badge severity={tool.risk}>{tool.risk}</Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-3 pt-0">
                  <p className="m-0 text-xs leading-relaxed text-content-secondary">
                    {tool.description}
                  </p>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Badge tone="neutral">{tool.toolset}</Badge>
                    <Badge tone={tool.enabled ? "ok" : "neutral"}>
                      {tool.enabled ? "Enabled" : "Disabled"}
                    </Badge>
                    {tool.requiresApproval ? (
                      <Badge tone="warning">
                        <span className="inline-flex items-center gap-1">
                          <ShieldCheck aria-hidden="true" className="h-3 w-3" />
                          <span>Approval Gate</span>
                        </span>
                      </Badge>
                    ) : null}
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="skills">
          <div className="grid gap-3 md:grid-cols-2">
            {skills.map((skill) => (
              <Card key={skill.name} surface="surface">
                <CardHeader className="pb-2">
                  <div className="flex items-start justify-between gap-2">
                    <CardTitle className="text-sm">{skill.name}</CardTitle>
                    <Badge tone={skill.installed ? "accent" : "neutral"}>{skill.category}</Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-3 pt-0">
                  <p className="m-0 text-xs leading-relaxed text-content-secondary">
                    {skill.description}
                  </p>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {skill.triggers.map((trigger) => (
                      <code
                        className="rounded border border-line-subtle bg-inset px-2 py-0.5 text-[11px] text-accent-text"
                        key={trigger}
                      >
                        {trigger}
                      </code>
                    ))}
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="memory">
          {memory.length === 0 ? (
            <Card surface="surface">
              <CardContent className="py-10 text-center text-sm text-content-muted">
                No memory records indexed yet.
              </CardContent>
            </Card>
          ) : (
            <div className="grid gap-3 md:grid-cols-2">
              {memory.map((entry) => (
                <Card key={entry.id} surface="surface">
                  <CardHeader className="pb-2">
                    <div className="flex items-center justify-between gap-2">
                      <CardTitle className="font-mono text-sm">{entry.key}</CardTitle>
                      <Badge tone="accent">{entry.scope}</Badge>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-2 pt-0">
                    <p className="m-0 text-xs leading-relaxed text-content-secondary">
                      {entry.summary}
                    </p>
                    <div className="text-[11px] text-content-muted">Updated: {entry.updatedAt}</div>
                  </CardContent>
                </Card>
              ))}
            </div>
          )}
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="cron">
          {cronJobs.length === 0 ? (
            <Card surface="surface">
              <CardContent className="py-10 text-center text-sm text-content-muted">
                {connectionState === "connected"
                  ? "No scheduled cron jobs returned by cron.list."
                  : "Connect to a live Hermes gateway to inspect scheduled cron jobs via cron.list."}
              </CardContent>
            </Card>
          ) : (
            <div className="grid gap-3 md:grid-cols-2">
              {cronJobs.map((job) => (
                <Card key={job.id} surface="surface">
                  <CardHeader className="pb-2">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <CardTitle className="text-sm">{job.name}</CardTitle>
                        <code className="text-xs text-accent-text">{job.schedule}</code>
                      </div>
                      <Badge tone={job.enabled ? "ok" : "neutral"}>
                        {job.enabled ? "Enabled" : "Paused"}
                      </Badge>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-2 pt-0 text-xs text-content-secondary">
                    <p className="m-0">{job.prompt}</p>
                    <div className="flex flex-wrap items-center gap-2 text-[11px] text-content-muted">
                      <span>Platform: {job.platform}</span>
                      {job.last_status ? (
                        <Badge tone={job.last_status === "success" ? "ok" : "danger"}>
                          Last: {job.last_status}
                        </Badge>
                      ) : null}
                      {job.next_run_at ? (
                        <span className="tabular-nums">
                          Next: {new Date(job.next_run_at).toLocaleString()}
                        </span>
                      ) : null}
                    </div>
                  </CardContent>
                </Card>
              ))}
            </div>
          )}
        </TabsContent>

        <TabsContent className="hermes-scroll mt-3 flex-1 overflow-y-auto" value="kanban">
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            {KANBAN_COLUMNS.map((col) => {
              const items = kanban.filter((card) => card.column === col.id);
              return (
                <section
                  aria-label={`${col.label} column`}
                  className="flex flex-col gap-2 rounded-xl border border-line-subtle bg-surface p-3"
                  key={col.id}
                >
                  <div className="flex items-center justify-between gap-2 border-b border-line-subtle pb-2">
                    <h3 className="m-0 text-xs font-semibold uppercase tracking-wider text-content-secondary">
                      {col.label}
                    </h3>
                    <Badge tone="neutral">{items.length}</Badge>
                  </div>
                  {items.length === 0 ? (
                    <p className="py-4 text-center text-xs text-content-muted">No items</p>
                  ) : (
                    items.map((item) => (
                      <article
                        className="rounded-lg border border-line-subtle bg-inset p-3"
                        key={item.id}
                      >
                        <div className="text-xs font-medium text-content">{item.title}</div>
                        <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-content-muted">
                          <code>{item.owner}</code>
                          <Badge
                            tone={
                              item.priority === "high"
                                ? "warning"
                                : item.priority === "medium"
                                  ? "accent"
                                  : "neutral"
                            }
                          >
                            {item.priority}
                          </Badge>
                        </div>
                      </article>
                    ))
                  )}
                </section>
              );
            })}
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
}
