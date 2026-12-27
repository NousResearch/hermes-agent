/**
 * ClaudeSidebar — the chat-first half of the dashboard sidebar.
 *
 * Mirrors Claude's information architecture on top of Hermes' existing
 * surfaces, without re-implementing the transcript (that stays the embedded
 * TUI):
 *
 *   New chat       → fresh PTY (`/chat?new=<nonce>`), optional workspace pick
 *   Search         → ⌘K dialog over `/api/sessions/search`
 *   Projects       → workspaces from `/api/chat/workspaces`, each expandable
 *                    into its own threads (`/api/sessions?cwd_prefix=…`)
 *   Library        → /skills      Scheduled → /cron      Plugins → /plugins
 *   Chats          → pinned chats, then threads bucketed by recency
 *
 * Everything here is navigation and read-only listing: no session mutation
 * (that stays on the Sessions page) and no PTY ownership. Fetches are
 * best-effort — a failure leaves the terminal pane untouched.
 */

import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  Clock,
  Folder,
  MessageSquarePlus,
  Plus,
  Puzzle,
  Search,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router";

import { SessionSearchDialog } from "@/components/claude-sidebar/search-dialog";
import { useI18n } from "@/i18n";
import { api, type SessionInfo } from "@/lib/api";
import {
  type WorkspaceOption,
  workspaceOptions as toWorkspaceOptions,
  writeStoredWorkspace,
} from "@/lib/chat-workspaces";
import {
  groupThreadsByRecency,
  partitionPinned,
  projectName,
  threadTitle,
  type ThreadBucketKey,
} from "@/lib/session-threads";
import { cn, timeAgo } from "@/lib/utils";

const SESSION_LIMIT = 60;
const REFRESH_MS = 20_000;
const PROJECT_LIMIT = 8;
const PROJECT_THREAD_LIMIT = 6;

/** The one shortcut the ⌘K handler in this file listens for, on every OS. */
const SEARCH_SHORTCUT =
  typeof navigator !== "undefined" && /Mac/i.test(navigator.platform) ? "⌘K" : "Ctrl K";

export interface ClaudeSidebarProps {
  /** Desktop rail mode: icons only, no lists. */
  collapsed: boolean;
  /** Management profile scoping every listing. */
  profile?: string;
  /** Session currently resumed in the terminal (highlighted row). */
  activeSessionId?: string | null;
  /** Close the mobile drawer after a navigation. */
  onNavigate?: () => void;
}

interface RowProps {
  icon: ReactNode;
  label: string;
  onClick: () => void;
  collapsed?: boolean;
  active?: boolean;
  trailing?: ReactNode;
  title?: string;
}

function Row({ icon, label, onClick, collapsed, active, trailing, title }: RowProps) {
  return (
    <button
      aria-current={active ? "page" : undefined}
      className={cn(
        "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[0.8125rem]",
        "transition-colors",
        active
          ? "bg-current/10 text-midground"
          : "text-text-secondary hover:bg-current/5 hover:text-midground",
        collapsed && "lg:justify-center lg:px-0",
      )}
      onClick={onClick}
      title={title ?? label}
      type="button"
    >
      <span className="flex h-4 w-4 shrink-0 items-center justify-center">{icon}</span>
      <span className={cn("min-w-0 flex-1 truncate", collapsed && "lg:hidden")}>{label}</span>
      {trailing ? (
        <span className={cn("shrink-0 text-text-tertiary", collapsed && "lg:hidden")}>
          {trailing}
        </span>
      ) : null}
    </button>
  );
}

function SectionLabel({ children, collapsed }: { children: ReactNode; collapsed: boolean }) {
  if (collapsed) return null;
  return (
    <p className="px-2.5 pb-1 pt-3 text-[0.6875rem] font-medium tracking-[0.02em] text-text-tertiary">
      {children}
    </p>
  );
}

function ThreadRow({
  session,
  active,
  label,
  onPick,
}: {
  session: SessionInfo;
  active: boolean;
  label: string;
  onPick: (session: SessionInfo) => void;
}) {
  const hint = [label, session.preview?.trim().slice(0, 200)].filter(Boolean).join("\n\n");
  return (
    <button
      aria-current={active ? "page" : undefined}
      className={cn(
        "group flex w-full items-baseline gap-2 rounded-lg px-2.5 py-[0.4375rem] text-left",
        "text-[0.8125rem] transition-colors",
        active
          ? "bg-current/10 text-midground"
          : "text-text-secondary hover:bg-current/5 hover:text-midground",
      )}
      onClick={() => onPick(session)}
      title={hint || label}
      type="button"
    >
      <span className="min-w-0 flex-1 truncate">{label}</span>
      <span className="shrink-0 text-[0.6875rem] text-text-tertiary opacity-0 transition-opacity group-hover:opacity-100">
        {timeAgo(session.last_active || session.started_at || 0)}
      </span>
    </button>
  );
}

const BUCKET_LABEL_KEYS: Record<ThreadBucketKey, string> = {
  today: "today",
  yesterday: "yesterday",
  previous7: "previous7",
  previous30: "previous30",
  older: "older",
};

export function ClaudeSidebar({
  collapsed,
  profile,
  activeSessionId,
  onNavigate,
}: ClaudeSidebarProps) {
  const { t } = useI18n();
  const navigate = useNavigate();
  const [sessions, setSessions] = useState<SessionInfo[]>([]);
  const [projects, setProjects] = useState<WorkspaceOption[]>([]);
  const [projectsOpen, setProjectsOpen] = useState(true);
  const [openProject, setOpenProject] = useState<string | null>(null);
  const [projectThreads, setProjectThreads] = useState<Record<string, SessionInfo[]>>({});
  const [searchOpen, setSearchOpen] = useState(false);

  const loadSessions = useCallback(() => {
    api
      .getSessions(SESSION_LIMIT, 0, {
        profile,
        order: "recent",
        excludeSources: ["cron"],
        minMessages: 1,
      })
      .then((response) => setSessions(response.sessions ?? []))
      .catch(() => {
        /* sidebar is best-effort — the terminal pane must keep working */
      });
  }, [profile]);

  useEffect(() => {
    loadSessions();
    const timer = window.setInterval(loadSessions, REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [loadSessions]);

  useEffect(() => {
    api
      .getChatWorkspaces(profile)
      .then((data) => setProjects(toWorkspaceOptions(data).slice(0, PROJECT_LIMIT)))
      .catch(() => setProjects([]));
  }, [profile]);

  // ⌘K / Ctrl+K opens search from anywhere in the dashboard.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setSearchOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const startNewChat = useCallback(
    (workspace?: string) => {
      if (workspace) writeStoredWorkspace(profile, workspace);
      onNavigate?.();
      navigate(`/chat?new=${Date.now()}`);
    },
    [navigate, onNavigate, profile],
  );

  const openThread = useCallback(
    (session: SessionInfo) => {
      if (!session.id) return;
      onNavigate?.();
      navigate(`/chat?resume=${encodeURIComponent(session.id)}`);
    },
    [navigate, onNavigate],
  );

  const openRoute = useCallback(
    (path: string) => {
      onNavigate?.();
      navigate(path);
    },
    [navigate, onNavigate],
  );

  const toggleProject = useCallback(
    (path: string) => {
      setOpenProject((current) => (current === path ? null : path));
      if (projectThreads[path]) return;
      api
        .getSessions(PROJECT_THREAD_LIMIT, 0, {
          profile,
          order: "recent",
          cwdPrefix: path,
          minMessages: 1,
        })
        .then((response) =>
          setProjectThreads((current) => ({ ...current, [path]: response.sessions ?? [] })),
        )
        .catch(() =>
          setProjectThreads((current) => ({ ...current, [path]: [] })),
        );
    },
    [profile, projectThreads],
  );

  const { pinned, rest } = useMemo(() => partitionPinned(sessions), [sessions]);
  const buckets = useMemo(() => groupThreadsByRecency(rest), [rest]);
  const untitled = t.claudeNav.untitled;

  return (
    <>
      <div className={cn("flex shrink-0 flex-col gap-0.5 px-2 pt-2", collapsed && "lg:items-center")}>
        <Row
          collapsed={collapsed}
          icon={<Plus className="h-4 w-4" />}
          label={t.claudeNav.newChat}
          onClick={() => startNewChat()}
        />
        <Row
          collapsed={collapsed}
          icon={<Search className="h-4 w-4" />}
          label={t.claudeNav.search}
          onClick={() => setSearchOpen(true)}
          trailing={
            <kbd className="text-[0.625rem] tracking-wide">{SEARCH_SHORTCUT}</kbd>
          }
        />
        <Row
          collapsed={collapsed}
          icon={<Folder className="h-4 w-4" />}
          label={t.claudeNav.projects}
          onClick={() => setProjectsOpen((open) => !open)}
          trailing={
            projectsOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )
          }
        />
        <Row
          collapsed={collapsed}
          icon={<BookOpen className="h-4 w-4" />}
          label={t.claudeNav.library}
          onClick={() => openRoute("/skills")}
        />
        <Row
          collapsed={collapsed}
          icon={<Clock className="h-4 w-4" />}
          label={t.claudeNav.scheduled}
          onClick={() => openRoute("/cron")}
        />
        <Row
          collapsed={collapsed}
          icon={<Puzzle className="h-4 w-4" />}
          label={t.claudeNav.plugins}
          onClick={() => openRoute("/plugins")}
        />
      </div>

      <div
        className={cn(
          "min-h-0 flex-1 overflow-y-auto overflow-x-hidden px-2 pb-2",
          collapsed && "lg:hidden",
        )}
      >
        {projectsOpen && (
          <section aria-label={t.claudeNav.projects}>
            <SectionLabel collapsed={collapsed}>{t.claudeNav.projects}</SectionLabel>
            {projects.length === 0 ? (
              <p className="px-2.5 py-1 text-[0.75rem] text-text-tertiary">
                {t.claudeNav.noProjects}
              </p>
            ) : (
              <ul className="flex flex-col">
                {projects.map((project) => {
                  const expanded = openProject === project.value;
                  const threads = projectThreads[project.value];
                  const name = projectName(project.value, project.label);
                  return (
                    <li key={project.value}>
                      <div
                        className={cn(
                          "group flex items-center gap-1 rounded-lg pr-1",
                          "text-text-secondary hover:bg-current/5 hover:text-midground",
                        )}
                      >
                        <button
                          aria-expanded={expanded}
                          className="flex min-w-0 flex-1 items-center gap-2 px-2.5 py-[0.4375rem] text-left text-[0.8125rem]"
                          onClick={() => toggleProject(project.value)}
                          title={project.value}
                          type="button"
                        >
                          {expanded ? (
                            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-text-tertiary" />
                          ) : (
                            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-text-tertiary" />
                          )}
                          <span className="min-w-0 flex-1 truncate">{name}</span>
                        </button>
                        <button
                          aria-label={t.claudeNav.projectNewChat.replace("{name}", name)}
                          className="shrink-0 rounded-md p-1 text-text-tertiary opacity-0 transition-opacity hover:bg-current/10 hover:text-midground group-hover:opacity-100"
                          onClick={() => startNewChat(project.value)}
                          title={t.claudeNav.projectNewChat.replace("{name}", name)}
                          type="button"
                        >
                          <MessageSquarePlus className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      {expanded && (
                        <ul className="mb-1 ml-4 flex flex-col border-l border-current/10 pl-1">
                          {threads === undefined ? (
                            <li className="px-2.5 py-1 text-[0.75rem] text-text-tertiary">
                              {t.claudeNav.loading}
                            </li>
                          ) : threads.length === 0 ? (
                            <li className="px-2.5 py-1 text-[0.75rem] text-text-tertiary">
                              {t.claudeNav.noChats}
                            </li>
                          ) : (
                            threads.map((session) => (
                              <li key={session.id}>
                                <ThreadRow
                                  active={session.id === activeSessionId}
                                  label={threadTitle(session, untitled)}
                                  onPick={openThread}
                                  session={session}
                                />
                              </li>
                            ))
                          )}
                        </ul>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        )}

        <section aria-label={t.claudeNav.chats}>
          {pinned.length > 0 && (
            <>
              <SectionLabel collapsed={collapsed}>{t.claudeNav.pinned}</SectionLabel>
              <ul className="flex flex-col">
                {pinned.map((session) => (
                  <li key={session.id}>
                    <ThreadRow
                      active={session.id === activeSessionId}
                      label={threadTitle(session, untitled)}
                      onPick={openThread}
                      session={session}
                    />
                  </li>
                ))}
              </ul>
            </>
          )}

          {buckets.length === 0 && pinned.length === 0 ? (
            <>
              <SectionLabel collapsed={collapsed}>{t.claudeNav.chats}</SectionLabel>
              <p className="px-2.5 py-1 text-[0.75rem] text-text-tertiary">{t.claudeNav.noChats}</p>
            </>
          ) : (
            buckets.map((bucket) => (
              <div key={bucket.key}>
                <SectionLabel collapsed={collapsed}>
                  {t.claudeNav[BUCKET_LABEL_KEYS[bucket.key] as keyof typeof t.claudeNav] as string}
                </SectionLabel>
                <ul className="flex flex-col">
                  {bucket.sessions.map((session) => (
                    <li key={session.id}>
                      <ThreadRow
                        active={session.id === activeSessionId}
                        label={threadTitle(session, untitled)}
                        onPick={openThread}
                        session={session}
                      />
                    </li>
                  ))}
                </ul>
              </div>
            ))
          )}
        </section>
      </div>

      {searchOpen && (
        <SessionSearchDialog onClose={() => setSearchOpen(false)} profile={profile} />
      )}
    </>
  );
}
