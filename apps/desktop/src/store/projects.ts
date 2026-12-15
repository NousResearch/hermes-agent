import { replaceEqualDeep } from "@tanstack/react-query";
import { atom, computed } from "nanostores";

import { setSessionProjectMembershipRemote } from "@/api/sessions";
import type { NewSessionPlacement } from "@/app/chat/new-session-drag";
import {
  excludeProjectSessions,
  liveSessionProjectId,
  NO_PROJECT_ID,
  projectOwnerBySessionId,
  type SidebarProjectTree,
} from "@/app/chat/sidebar/projects/workspace-groups";
import type {
  HermesGitBaseBranch,
  HermesGitBranch,
  HermesWorktreeAddOptions,
  HermesWorktreeInclude,
} from "@/global";
import {
  getHermesConfig,
  hermesApi,
  type HermesGateway,
  type SessionInfo,
} from "@/hermes";
import { translateNow } from "@/i18n";
import { isDesktopFsRemoteMode, writeDesktopFileText } from "@/lib/desktop-fs";
import {
  desktopGit,
  desktopGitFor,
  type GitOwnerRoute,
  scanRemoteWorkspaceRepos,
} from "@/lib/desktop-git";
import { isMissingRestEndpoint, isMissingRpcMethod } from "@/lib/gateway-rpc";
import { isUnderPath } from "@/lib/path-compare";
import { stampRowsWithOwningConnection } from "@/lib/session-owner-stamp";
import {
  nextDeltaFenceTick,
  recordDeltaRefreshCommit,
} from "@/store/delta-refresh-watermarks";
import { revealFile } from "@/store/file-actions";
import {
  $gateway,
  activeGateway,
  activeGatewayConnectionId,
  ensureActiveGatewayOpen,
  isActivePrimary,
} from "@/store/gateway";
import { setGatewayProjectAppearance } from "@/store/gateway-project-looks";
import {
  $sidebarShowAllSessions,
  setSidebarAgentsGrouped,
} from "@/store/layout";
import { notify } from "@/store/notifications";
import { scopedPinnedIdsForConnection } from "@/store/pinned-session-hints";
import { evictRemovedPortalRows } from "@/store/portal-project-delta";
import { ownerSupportsProjectMembership } from "@/store/portal-projects";
import {
  $activeGatewayProfile,
  $newChatProfile,
  $profiles,
  $profileScope,
  ALL_PROFILES,
  normalizeProfileKey,
  requestFreshSession,
} from "@/store/profile";
import { $projectScope } from "@/store/project-scope";
import {
  $currentCwd,
  $selectedStoredSessionId,
  $sessions,
  sessionMatchesStoredId,
  setCurrentCwd,
  setSessions,
  workspaceCwdForNewSession,
} from "@/store/session";
import {
  $removedSessionIds,
  $sessionMutationsInFlight,
  captureSessionTombstoneGenerations,
  sessionRemovalIntersected,
  type SessionTombstoneGenerationSnapshot,
  takeSessionRemovalOwners,
  tombstoneRowIds,
} from "@/store/session-removal";
import type { ProjectInfo, ProjectsPayload } from "@/types/hermes";

import { recordFeatureUse } from "./desktop-metrics";

// First-class, per-profile Projects (named, multi-folder workspaces). State is
// served by the live gateway's `projects.*` JSON-RPC methods, which wrap the
// per-profile projects.db store. The sidebar groups sessions by project folder
// membership; these atoms are the renderer's cached view.

export const $projects = atom<ProjectInfo[]>([]);

// The atom itself lives in ./project-tree (a leaf); re-exported here so every
// existing import path keeps working — projects.ts remains its only writer.
import { pickProjectFolder, pickProjectFolders } from "./project-folder-picker";
import { $projectTree } from "./project-tree";
import { confirmLowDiskRetry, worktreeLowDiskOf } from "./worktree-low-disk";
export { $projectTree };
export { pickProjectFolder, pickProjectFolders };

let projectTreeConnectionId: null | string = null;

/** Captured serving source, including primary-local trees whose rows stay bare. */
export function getProjectTreeConnectionId(): null | string {
  return projectTreeConnectionId;
}
export const $activeProjectId = atom<null | string>(null);

// The authoritative project -> repo -> lane tree (overview), served by
// `projects.tree`. Lanes carry counts + structure; per-project session rows are
// fetched lazily on drill-in via `fetchProjectSessions`. This is the single
// source of project membership — the desktop no longer derives it.
export const $projectTreeLoading = atom(false);
// Backend-resolved session -> project owner, the ONE authority the row
// classifiers (filter, bucket, color, label) and the lane overlay share, so a
// sibling worktree the git probe assigned to its repo project never re-files
// under an umbrella folder by cwd.
export const $projectOwnerBySessionId = computed(
  $projectTree,
  projectOwnerBySessionId,
);

// False when the connected backend predates the projects.* JSON-RPC surface
// (same semver label, older install). Null until the first probe.
export const $projectsRpcAvailable = atom<boolean | null>(null);

function markProjectsRpcSuccess(): void {
  $projectsRpcAvailable.set(true);
}

function markProjectsRpcFailure(err: unknown): void {
  if (isMissingRpcMethod(err)) {
    $projectsRpcAvailable.set(false);
  }
}

function projectsStaleBackendError(): Error {
  return new Error(translateNow("sidebar.projects.staleBackend"));
}

// True while the disk scan is in flight (drives the "finding repos" hint).
export const $reposScanning = atom(false);

// Enter a project: scope the sidebar to it and make it the active project
// (best-effort — the durable pointer is nice-to-have, the view scope is the
// point). Never opens a session.
export function enterProject(id: string): void {
  $projectScope.set(id);
  recordFeatureUse("projects");

  // Only explicit, persisted projects (ids are `p_<hex>`) become active. Auto
  // projects (ids are filesystem paths) and the Home bucket have no durable row
  // to pin, so they're view-scope only.
  if (id.startsWith("p_")) {
    void setActiveProject(id).catch(() => undefined);
  }
}

// A project's working root: its primary folder, else the first repo that has
// one. Empty for the path-less Home bucket. (The sidebar's `projectTreeCwd` is
// the same rule over the same tree — this is the store-side copy so the store
// doesn't reach into the sidebar's React module.)
export const projectRootCwd = (
  project: SidebarProjectTree | undefined,
): string =>
  (
    project?.path ||
    project?.repos.find((repo) => repo.path)?.path ||
    ""
  ).trim();

// ⌘K "go to project": flip the sidebar into grouped mode and enter the project
// — a pure scope switch, same as clicking the overview row (never spends main).
// With `newSession` (⌘-select / ⌘-Enter) it also lands on a fresh session draft
// anchored at the project root — stacked as a tab when main already holds a
// chat (palette opens are opens-from-nowhere). A path-less project (the Home
// bucket) gets a plain detached draft.
export function goToProject(
  id: string,
  options?: { newSession?: boolean },
): void {
  setSidebarAgentsGrouped(true);
  enterProject(id);

  if (!options?.newSession) {
    return;
  }

  const cwd = projectRootCwd($projectTree.get().find((node) => node.id === id));

  if (cwd) {
    requestStartWorkSession(cwd, undefined, { openTab: true });
  } else {
    requestFreshSession();
  }
}

// The cwd a NEW chat should start in.
//
// A new chat starts in Home (no folder) however the sidebar is scoped; the
// composer's folder pill (or a project's own "+") is how you pick a project.
// Only an explicit default-project-dir setting pre-attaches (detached
// otherwise — in BOTH local and remote mode; a bare new chat never inherits
// the sticky remembered cwd, #57911 / #84220).
//
// Being scoped into a project (the $projectScope atom) used to root cmd-n and
// the trunk "+" at that project's root, and the scope is persisted, so after a
// restart every new chat landed in whichever project was entered last. It no
// longer does: the focused session's stored cwd is not inherited either — after
// a restart that's the just-resumed session, whose stored cwd is often a
// home-dir fallback (#71873, #80213, #77496).
export function resolveNewSessionCwd(profile?: string): string {
  const scope = $projectScope.get();

  // Inside Home, "no folder" is the point: a new chat must stay detached rather
  // than silently attaching to the configured default dir and leaving Home.
  if (scope === NO_PROJECT_ID) {
    return "";
  }

  // A tile names its profile before $newChatProfile catches up. The folder
  // belongs to that profile, which on a browser host is its own stored default.
  const owner = (
    profile?.trim() ||
    $newChatProfile.get() ||
    $activeGatewayProfile.get()
  ).trim();

  return workspaceCwdForNewSession(owner);
}

// Entering a project moves the live workspace only when main holds a fresh
// draft: the draft has no folder of its own yet, and the project root is where
// its first message should run. A stored conversation keeps its cwd — entering
// is a scope switch, and moving the workspace under the selected chat re-pointed
// Files/Review and the composer's Git context at the project while the
// transcript stayed on the old session (#72772). The next new chat still lands
// in the project through resolveNewSessionCwd.
export function followEnteredProjectCwd(cwd: string): void {
  const target = cwd.trim();

  if (
    !target ||
    $selectedStoredSessionId.get() ||
    target === $currentCwd.get()
  ) {
    return;
  }

  setCurrentCwd(target);
}

// The project (explicit or auto) that owns `cwd`, by longest path match across
// the live tree. Null when no project covers it (it'll surface as a fresh
// auto-project on the next tree refresh).
export function projectIdForCwd(cwd: string): null | string {
  let best: null | string = null;
  let bestLen = -1;

  for (const project of $projectTree.get()) {
    // Match project + repo roots AND each worktree-lane path: a linked worktree
    // (e.g. a sibling `repo-retry`) lives OUTSIDE the repo root, so root-prefix
    // matching alone would miss it — but it's still part of the project.
    const paths = [
      project.path,
      ...project.repos.flatMap((repo) => [
        repo.path,
        ...repo.groups.map((group) => group.path),
      ]),
    ];

    for (const path of paths) {
      const p = (path || "").trim();

      if (p && isUnderPath(p, cwd) && p.length > bestLen) {
        bestLen = p.length;
        best = project.id;
      }
    }
  }

  return best;
}

// The display NAME of the explicit, named project owning `cwd` (longest path
// match), or null when the cwd sits in no named project. The status bar reads
// this to label the workspace by project instead of the bare cwd leaf. We skip
// auto-projects (a repo root promoted with no projects.db row) and the synthetic
// Home bucket on purpose: those have no human name, so their sessions keep the
// cwd-leaf label — matching the backend `_project_info_for_cwd`, which
// only resolves projects.db rows, so the desktop and TUI name the same session
// identically without threading a second per-session copy through session.info.
export function projectNameForCwd(cwd: string): null | string {
  const target = (cwd || "").trim();

  if (!target) {
    return null;
  }

  let best: null | string = null;
  let bestLen = -1;

  for (const project of $projectTree.get()) {
    if (project.isAuto || project.isNoProject) {
      continue;
    }

    const paths = [
      project.path,
      ...project.repos.flatMap((repo) => [
        repo.path,
        ...repo.groups.map((group) => group.path),
      ]),
    ];

    for (const path of paths) {
      const p = (path || "").trim();

      if (p && isUnderPath(p, target) && p.length > bestLen) {
        bestLen = p.length;
        best = project.label;
      }
    }
  }

  return best;
}

// The active session's agent relocated itself (created/entered another repo or
// worktree via the terminal — backend re-anchors its cwd and emits session.info).
// Re-pull projects + tree so a freshly created/auto project and the relocated
// session row show live, then follow the view into the session's new project
// (from the overview or a now-stale project alike). Caller gates this on a real
// same-session cwd move, so a plain session switch never reaches here.
export async function followActiveSessionCwd(cwd: string): Promise<void> {
  const target = cwd.trim();

  if (!target) {
    return;
  }

  await Promise.all([refreshProjects(), refreshProjectTree()]);

  // Resolve only after the refresh, so a just-created/auto project is in the tree.
  const projectId = projectIdForCwd(target);

  if (projectId) {
    // The Projects tree only renders in grouped mode, so flip the sidebar into
    // it — otherwise following from the flat Sessions list would change scope
    // invisibly. Then drill into the thread's project.
    setSidebarAgentsGrouped(true);

    if (projectId !== $projectScope.get()) {
      enterProject(projectId);
    }
  }
}

// Issue a request on whichever gateway is currently active, reconnecting once
// if the socket dropped. Projects are per-profile, so they intentionally follow
// the active gateway just like the session list does.
async function openActiveGateway(): Promise<HermesGateway> {
  let gateway = activeGateway();

  if (!gateway || gateway.connectionState !== "open") {
    gateway = await ensureActiveGatewayOpen();
  }

  if (!gateway) {
    throw new Error("Hermes gateway is not connected");
  }

  return gateway;
}

async function gatewayRequest<T>(
  method: string,
  params: Record<string, unknown> = {},
): Promise<T> {
  return (await openActiveGateway()).request<T>(method, params);
}

function viewingAllProfiles(): boolean {
  return $profileScope.get() === ALL_PROFILES && $profiles.get().length > 1;
}

export function projectProfile(): null | string {
  const profile = normalizeProfileKey($activeGatewayProfile.get());

  return viewingAllProfiles() || profile === ALL_PROFILES ? null : profile;
}

// All profiles filters the sidebar. Writes still belong to the live gateway profile.
function writableProjectProfile(): string {
  const profile = normalizeProfileKey($activeGatewayProfile.get());

  if (!profile || profile === ALL_PROFILES) {
    throw new Error("Projects are unavailable while viewing all profiles");
  }

  return profile;
}

function projectParams(
  params: Record<string, unknown> = {},
  profile: null | string = projectProfile(),
): Record<string, unknown> {
  if (!profile) {
    throw new Error("Projects are unavailable while viewing all profiles");
  }

  return { ...params, profile };
}

async function gatewayRequestOn<T>(
  gateway: HermesGateway,
  method: string,
  params: Record<string, unknown> = {},
): Promise<T> {
  return gateway.request<T>(method, params);
}

function isRetryableProjectTreeReadError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? "");

  return (
    message.includes("request timed out") ||
    message.includes("gateway connection closed")
  );
}

interface ProjectRowOwner {
  connectionId: null | string;
  // `local` served as an active registry SECONDARY: its bare rows would
  // resolve to the window primary, so they need the owner tag.
  stampLocal: boolean;
}

interface ActiveProjectsContext extends ProjectRowOwner {
  gateway: HermesGateway;
  profile: string;
}

function projectRowOwner(): ProjectRowOwner {
  const connectionId = activeGatewayConnectionId();

  return {
    connectionId,
    stampLocal: connectionId === "local" && !isActivePrimary(),
  };
}

function stillOnProjectsContext(context: ActiveProjectsContext): boolean {
  return (
    stillOnWritableProjectOwner(context) && projectProfile() === context.profile
  );
}

// Writes follow the selected gateway/profile even if the sidebar is showing
// All profiles. That filter changes the view, not the destination.
function stillOnWritableProjectOwner(
  context: Omit<ActiveProjectsContext, "stampLocal">,
): boolean {
  return (
    activeGateway() === context.gateway &&
    normalizeProfileKey($activeGatewayProfile.get()) === context.profile &&
    activeGatewayConnectionId() === context.connectionId
  );
}

async function activeProjectsContext(
  profile = projectProfile(),
): Promise<ActiveProjectsContext> {
  const { connectionId, stampLocal } = projectRowOwner();

  if (!profile || profile === ALL_PROFILES) {
    throw new Error("Projects are unavailable while viewing all profiles");
  }

  const gateway = await openActiveGateway();

  if (!stillOnWritableProjectOwner({ connectionId, gateway, profile })) {
    throw new Error("Active Hermes profile changed while connecting");
  }

  return { connectionId, gateway, profile, stampLocal };
}

function applyPayload(payload: ProjectsPayload): void {
  $projects.set(payload.projects ?? []);
  $activeProjectId.set(payload.active_id ?? null);
}

let projectsRefreshGeneration = 0;

// Pull the full project list + active pointer. Best-effort: a failure (gateway
// not up yet) leaves the cached atoms intact so the sidebar doesn't flicker.
export async function refreshProjects(): Promise<void> {
  const generation = ++projectsRefreshGeneration;
  let context: ActiveProjectsContext | null = null;

  try {
    context = await activeProjectsContext();

    const payload = await gatewayRequestOn<ProjectsPayload>(
      context.gateway,
      "projects.list",
      projectParams({}, context.profile),
    );

    if (
      generation !== projectsRefreshGeneration ||
      !stillOnProjectsContext(context)
    ) {
      return;
    }

    applyPayload(payload);
    markProjectsRpcSuccess();
  } catch (err) {
    if (
      context &&
      generation === projectsRefreshGeneration &&
      stillOnProjectsContext(context)
    ) {
      markProjectsRpcFailure(err);
    }
    // Backend may not be ready; keep the last known list.
  }
}

interface ProjectTreePayload {
  projects: SidebarProjectTree[];
  active_id: null | string;
  scoped_session_ids: string[];
}

// Expanded previews need the complete existing tree window before the renderer
// finds its two recency groups. Keep the normal three-row payload unchanged on
// legacy gateways; S4-capable gateways page 25 chats at a time per project.
const projectTreePreviewLimit = () =>
  $sidebarShowAllSessions.get() ? 2000 : 3;
export const PROJECT_SESSIONS_PAGE_SIZE = 25;
// The all-profiles fan-out reads one database per profile, so it is allowed the
// same headroom as the cross-profile session list rather than the interactive
// default.
const PROJECT_TREE_REQUEST_TIMEOUT_MS = 60_000;

async function gatewaySupportsProjectSessionsPaging(
  gateway: HermesGateway,
): Promise<boolean> {
  await gateway.waitForCapabilities?.();

  return gateway.projectSessionsPaging === true;
}

let projectTreeRefreshGeneration = 0;

// Like REST session-list rows, tree-only rows need their registry owner, stamped
// at the response boundary rather than derived on click. The canonical stamper
// owns the rules: a row that already names an owner is never re-owned, and
// `local` stays bare so the primary keeps the legacy profile door (#94166).
// The one addition is `local` as a registry secondary (see ProjectRowOwner).
function stampProjectSessions(
  sessions: SessionInfo[],
  owner: ProjectRowOwner,
): SessionInfo[] {
  if (owner.connectionId !== "local") {
    return stampRowsWithOwningConnection(sessions, owner.connectionId);
  }

  return owner.stampLocal
    ? sessions.map((session) =>
        session.connection_id?.trim()
          ? session
          : { ...session, connection_id: "local" },
      )
    : sessions;
}

/** Apply a pure tree transform only when `$projectTree` is non-empty and belongs to `owner`'s connection.
 *  Keeps `projects.ts` the sole writer of `$projectTree` while delta-patch transforms stay in session-delta-patch. */
export function updateProjectTreeForOwner(
  owner: { connectionId: null | string; profile: string },
  transform: (projects: SidebarProjectTree[]) => SidebarProjectTree[],
): boolean {
  const current = $projectTree.get();

  if (!current.length) {
    return false;
  }

  const treeConn = (projectTreeConnectionId ?? "").trim() || null;
  const ownerConn = (owner.connectionId ?? "").trim() || null;

  if (
    (treeConn === "local" ? null : treeConn) !==
    (ownerConn === "local" ? null : ownerConn)
  ) {
    return false;
  }

  const next = transform(current);

  if (next === current) {
    return false;
  }

  $projectTree.set(next);

  return true;
}

function tagProjectSessionConnection(
  project: SidebarProjectTree,
  owner: ProjectRowOwner,
): SidebarProjectTree {
  if (
    !owner.connectionId ||
    (owner.connectionId === "local" && !owner.stampLocal)
  ) {
    return project;
  }

  return {
    ...project,
    ...(project.previewSessions
      ? {
          previewSessions: stampProjectSessions(project.previewSessions, owner),
        }
      : {}),
    ...(project.shelfSessions
      ? { shelfSessions: stampProjectSessions(project.shelfSessions, owner) }
      : {}),
    repos: project.repos.map((repo) => ({
      ...repo,
      groups: repo.groups.map((group) => ({
        ...group,
        sessions: stampProjectSessions(group.sessions, owner),
      })),
    })),
  };
}

function applyProjectTreePayload(
  res: ProjectTreePayload,
  owner: ProjectRowOwner,
  refreshStartedAt?: number,
  scopeProfile?: string,
): void {
  const scoped = new Set(res.scoped_session_ids ?? []);
  projectTreeConnectionId = owner.connectionId;
  // The tree refreshes on every sessions.changed and window focus, and most of
  // those answers are unchanged. Keep unchanged nodes by reference so the
  // entered project doesn't refetch and rebuild on a no-op (#77591).
  $projectTree.set(
    replaceEqualDeep(
      $projectTree.get(),
      (res.projects ?? []).map((project) =>
        tagProjectSessionConnection(project, owner),
      ),
    ),
  );

  if (refreshStartedAt !== undefined) {
    recordDeltaRefreshCommit({
      connectionId: owner.connectionId,
      kind:
        !scopeProfile || scopeProfile === "all" || scopeProfile === ALL_PROFILES
          ? "connection"
          : "owner",
      profile: scopeProfile,
      startedAt: refreshStartedAt,
      target: "projectTree",
    });
  }

  $activeProjectId.set(res.active_id ?? null);
  const tombstones = $removedSessionIds.get();

  if (tombstones.size) {
    // Keep a tombstone while the backend still lists the id (delete pending on
    // its side) OR while its mutation is still in flight locally — dropping it
    // early flashes the row back until the RPC lands.
    const inFlight = $sessionMutationsInFlight.get();
    const pending = new Set(
      [...tombstones].filter((id) => scoped.has(id) || inFlight.has(id)),
    );

    if (pending.size !== tombstones.size) {
      // Settled removals: drop the cached copies the tombstone hid BEFORE it goes, or they flash back.
      evictRemovedPortalRows(
        takeSessionRemovalOwners(
          [...tombstones].filter((id) => !pending.has(id)),
        ),
      );
      $removedSessionIds.set(pending);
    }
  }
}

async function refreshProjectTreeOn(
  context: ActiveProjectsContext,
): Promise<void> {
  const generation = ++projectTreeRefreshGeneration;
  const { gateway, profile } = context;

  if (activeGateway() === gateway) {
    $projectTreeLoading.set(true);
  }

  try {
    const paged = await gatewaySupportsProjectSessionsPaging(gateway);
    const pinnedIds = paged
      ? scopedPinnedIdsForConnection(context.connectionId)
      : [];
    const requestParams = paged
      ? projectParams(
          {
            per_project_limit: PROJECT_SESSIONS_PAGE_SIZE,
            ...(pinnedIds.length ? { pinned_ids: pinnedIds } : {}),
          },
          profile,
        )
      : projectParams({ preview_limit: projectTreePreviewLimit() }, profile);
    let res: ProjectTreePayload;
    let fetchStartedAt = nextDeltaFenceTick();

    try {
      res = await gatewayRequestOn<ProjectTreePayload>(
        gateway,
        "projects.tree",
        requestParams,
      );
    } catch (error) {
      // A remote source switch can leave the first read RPC on a newly-opened
      // socket without a response even though the gateway remains healthy.
      // Retry once only while this exact gateway/profile is still foreground;
      // missing-method and other authoritative failures stay visible as-is.
      if (
        !isRetryableProjectTreeReadError(error) ||
        !stillOnProjectsContext(context)
      ) {
        throw error;
      }

      fetchStartedAt = nextDeltaFenceTick();
      res = await gatewayRequestOn<ProjectTreePayload>(
        gateway,
        "projects.tree",
        requestParams,
      );
    }

    if (
      generation !== projectTreeRefreshGeneration ||
      !stillOnProjectsContext(context)
    ) {
      return;
    }

    applyProjectTreePayload(res, context, fetchStartedAt, profile);
    markProjectsRpcSuccess();
  } catch (err) {
    if (
      generation === projectTreeRefreshGeneration &&
      stillOnProjectsContext(context)
    ) {
      markProjectsRpcFailure(err);
    }
  } finally {
    if (
      generation === projectTreeRefreshGeneration &&
      activeGateway() === gateway
    ) {
      $projectTreeLoading.set(false);
    }
  }
}

// Pull the authoritative project tree (overview structure + counts + preview
// sessions + the scoped-session-id set). Best-effort: a failure leaves the
// cached tree intact so the sidebar doesn't flicker.
export async function refreshProjectTree(): Promise<void> {
  if (viewingAllProfiles()) {
    await refreshProjectTreeAcrossProfiles();

    return;
  }

  try {
    await refreshProjectTreeOn(await activeProjectsContext());
  } catch {
    // Backend may not be ready; keep the last known tree.
  }
}

// The grouped sidebar in all-profiles mode. `projects.tree` answers for one
// backend's own profile, so it can only ever describe a slice of this view;
// the REST fan-out reads every profile's databases directly instead of asking
// us to hold a backend open per profile just to draw lanes.
async function refreshProjectTreeAcrossProfiles(): Promise<void> {
  const owner = projectRowOwner();
  const generation = ++projectTreeRefreshGeneration;
  $projectTreeLoading.set(true);

  try {
    const fetchStartedAt = nextDeltaFenceTick();
    const res = await hermesApi<ProjectTreePayload>({
      path: `/api/profiles/projects/tree?preview_limit=${projectTreePreviewLimit()}`,
      timeoutMs: PROJECT_TREE_REQUEST_TIMEOUT_MS,
    });

    // A profile switch mid-flight leaves this payload describing the wrong
    // scope; the newer refresh owns the tree.
    if (
      generation !== projectTreeRefreshGeneration ||
      !viewingAllProfiles() ||
      activeGatewayConnectionId() !== owner.connectionId
    ) {
      return;
    }

    applyProjectTreePayload(res, owner, fetchStartedAt, "all");
    markProjectsRpcSuccess();
  } catch (err) {
    markProjectsRpcFailure(err);
  } finally {
    if (generation === projectTreeRefreshGeneration) {
      $projectTreeLoading.set(false);
    }
  }
}

// Fully hydrated lanes (repo -> lane -> session rows) for one project, fetched
// when the user enters it. Same backend grouping as `projects.tree`, so ids and
// membership match exactly.
let projectSessionsRefreshGeneration = 0;

// A drill-in page read before an archive/delete committed can land after the
// projects.tree prune has dropped the tombstone, resurrecting the row in the
// entered project's lanes (#123685, same race as the sidebar refresh). The
// tombstone's generation snapshot survives the prune, so the same guard
// applies: reject rows whose removal lifecycle moved under this request.
// `excludeProjectSessions` keeps the project ref when nothing matches, so the
// no-removal common case stays identity-stable for the drill-in's memo.
function dropRemovedProjectSessions(
  project: SidebarProjectTree | null,
  removalSnapshot: SessionTombstoneGenerationSnapshot,
): SidebarProjectTree | null {
  if (!project) {
    return null;
  }

  const tombstones = $removedSessionIds.get();

  return excludeProjectSessions(project, (session) =>
    tombstoneRowIds(session).some(
      (id) =>
        tombstones.has(id) || sessionRemovalIntersected(removalSnapshot, id),
    ),
  );
}

// A drill-in only wants the LATEST request (an older one resolving late would
// paint the wrong project), so those are `supersedable` and resolve null when
// overtaken. A per-row "Show all" expansion is not: two rows expanding at once,
// or a drill-in elsewhere, must not silently leave the first row collapsed.
export async function fetchProjectSessions(
  projectId: string,
  {
    cursor,
    limit,
    supersedable = true,
  }: { cursor?: null | string; limit?: number; supersedable?: boolean } = {},
): Promise<SidebarProjectTree | null> {
  const generation = supersedable ? ++projectSessionsRefreshGeneration : null;
  const profile = projectProfile();

  if (!profile) {
    return null;
  }

  // Snapshot before the read: the guard must cover the whole request window.
  const removalSnapshot = captureSessionTombstoneGenerations();

  let context: ActiveProjectsContext | undefined;

  try {
    context = await activeProjectsContext();
    const paged = await gatewaySupportsProjectSessionsPaging(context.gateway);
    const pinnedIds =
      paged && !cursor
        ? scopedPinnedIdsForConnection(context.connectionId)
        : [];
    const rpcParams = paged
      ? projectParams(
          {
            limit: limit ?? PROJECT_SESSIONS_PAGE_SIZE,
            project_id: projectId,
            ...(cursor ? { cursor } : {}),
            ...(pinnedIds.length ? { pinned_ids: pinnedIds } : {}),
          },
          context.profile,
        )
      : projectParams({ project_id: projectId }, context.profile);

    const res = await gatewayRequestOn<{ project: SidebarProjectTree | null }>(
      context.gateway,
      "projects.project_sessions",
      rpcParams,
    );

    if (
      (generation !== null &&
        generation !== projectSessionsRefreshGeneration) ||
      !stillOnProjectsContext(context)
    ) {
      return null;
    }

    return dropRemovedProjectSessions(
      res.project ? tagProjectSessionConnection(res.project, context) : null,
      removalSnapshot,
    );
  } catch (error) {
    if (
      (generation !== null &&
        generation !== projectSessionsRefreshGeneration) ||
      profile !== projectProfile() ||
      (context && !stillOnProjectsContext(context))
    ) {
      return null;
    }

    throw error;
  }
}

// Mirror a successful rename into the cached project surfaces, the same
// optimistic-layer contract as moveSessionToProject: the backend row IS
// renamed, but the tree snapshot (overview previews + counts) still carries
// the old title until its next refresh — and the sidebar overlays live rows
// only where a live twin exists, so a snapshot-only row in the entered
// project kept the stale title until a profile switch (#123337). Patch every
// cached copy by lineage id, then re-pull the authoritative tree.
export function applyRenamedSessionTitle(
  sessionId: string,
  title: string | null,
): void {
  const next = title?.trim() || null;

  const tree = $projectTree.get();
  let changed = false;

  const renamedTree = tree.map((project) => {
    const renamed = renameProjectSessions(project, sessionId, next);

    changed ||= renamed !== project;

    return renamed;
  });

  if (changed) {
    $projectTree.set(renamedTree);
  }

  void refreshProjectTree();
}

/** Patch every cached copy of the renamed conversation inside one project
 *  node (lane rows + overview previews), keeping the node's reference when
 *  nothing matched — the tree keeps unchanged nodes by reference so the
 *  drill-in doesn't refetch on a no-op (#77591). */
function renameProjectSessions(
  project: SidebarProjectTree,
  sessionId: string,
  next: string | null,
): SidebarProjectTree {
  let changed = false;

  const rename = (sessions: SessionInfo[]): SessionInfo[] =>
    sessions.map((session) => {
      if (
        !sessionMatchesStoredId(session, sessionId) ||
        session.title === next
      ) {
        return session;
      }

      changed = true;

      return { ...session, title: next };
    });

  const repos = project.repos.map((repo) => {
    let repoChanged = false;

    const groups = repo.groups.map((group) => {
      const sessions = rename(group.sessions);

      if (sessions === group.sessions) {
        return group;
      }

      repoChanged = true;

      return { ...group, sessions };
    });

    if (!repoChanged) {
      return repo;
    }

    return { ...repo, groups };
  });

  const previewSessions = project.previewSessions
    ? rename(project.previewSessions)
    : project.previewSessions;
  const shelfSessions = project.shelfSessions
    ? rename(project.shelfSessions)
    : project.shelfSessions;

  if (!changed) {
    return project;
  }

  return {
    ...project,
    previewSessions,
    repos,
    ...(project.shelfSessions !== undefined ? { shelfSessions } : {}),
  };
}

// Rows from another registered machine carry its connection id; this route's own rows are often
// untagged (stampRowsWithOwningConnection skips local and unpinned reads), so only a foreign tag
// rules a row out.
function rowOnConnection(
  row: Pick<SessionInfo, "connection_id">,
  connectionId: null | string,
): boolean {
  const tag = row.connection_id?.trim();

  return !tag || tag === connectionId || (tag === "local" && !connectionId);
}

interface WorkspaceMovePayload {
  branch?: null | string;
  cwd?: string;
  git_repo_root?: null | string;
}

// Re-home a stored session into another project's root folder — the fix for a
// chat created in the wrong directory. Runs `session.workspace.move` first (so
// a mid-turn `session_busy` refusal aborts cleanly before changing membership),
// then updates `sessions.project_id` on `project_id`-capable backends.
export async function moveSessionToProject(
  sessionId: string,
  projectId: string,
  profile?: null | string,
): Promise<void> {
  const node = $projectTree.get().find((item) => item.id === projectId);
  const cwd = projectRootCwd(node);

  if (!cwd) {
    throw new Error(translateNow("sidebar.projects.moveNoFolder"));
  }

  // The move, the membership write and the cache patch all follow the owner captured here; the
  // context refuses if the window switched machine or profile while the gateway opened.
  const {
    connectionId,
    gateway,
    profile: activeProfile,
  } = await activeProjectsContext(writableProjectProfile());
  const ownerProfile = profile?.trim() || activeProfile;
  const owner = { connectionId, profile: ownerProfile };
  const isOwnerRow = (s: SessionInfo) =>
    (s.profile || "default").toLowerCase() === ownerProfile.toLowerCase();
  const ownerRows = $sessions.get().filter(isOwnerRow);
  const backendCapable = ownerSupportsProjectMembership(owner, ownerRows);

  // The shared owner refuses a move while a turn runs (its frozen policy would change under it).
  const res = await gatewayRequestOn<WorkspaceMovePayload>(
    gateway,
    "session.workspace.move",
    {
      cwd,
      session_key: sessionId,
      ...(profile ? { profile } : {}),
    },
  ).catch((err: unknown) => {
    throw (err as { data?: { reason?: string } })?.data?.reason ===
      "session_busy"
      ? new Error(translateNow("sidebar.projects.moveBusy"))
      : err;
  });

  const moved = res.cwd || cwd;
  const patchSessionRow = (extra?: { project_id?: string | null }) => {
    // After a switch, `$sessions` lists another machine's rows; a same-id copy there, or in another
    // profile on this machine, is not this chat.
    if (activeGatewayConnectionId() !== owner.connectionId) {
      return;
    }

    setSessions((prev) =>
      prev.map((s) =>
        isOwnerRow(s) &&
        rowOnConnection(s, owner.connectionId) &&
        sessionMatchesStoredId(s, sessionId)
          ? {
              ...s,
              cwd: moved,
              git_branch: res.branch ?? null,
              git_repo_root: res.git_repo_root ?? null,
              ...extra,
            }
          : s,
      ),
    );
  };
  patchSessionRow();

  if (backendCapable) {
    const isExplicitProject = Boolean(
      node
        ? !node.isAuto && !node.isNoProject
        : $projects.get().some((project) => project.id === projectId),
    );
    const membership = isExplicitProject
      ? ({ project_id: projectId, state: "assigned" } as const)
      : ({ state: "auto" } as const);

    try {
      // A null id is the window's own route, which the REST helper resolves when it sends: after a
      // machine switch that is the other machine, so the write cannot follow the move.
      if (
        !owner.connectionId &&
        activeGatewayConnectionId() !== owner.connectionId
      ) {
        throw new Error("Active Hermes connection changed during the move");
      }

      const updated = await setSessionProjectMembershipRemote(
        sessionId,
        membership,
        {
          ...(owner.connectionId ? { connectionId: owner.connectionId } : {}),
          profile: ownerProfile,
        },
      );
      patchSessionRow({
        project_id: Object.hasOwn(updated, "project_id")
          ? (updated.project_id ?? null)
          : isExplicitProject
            ? projectId
            : null,
      });
    } catch (err) {
      void refreshProjectTree();
      const detail = err instanceof Error ? err.message : String(err ?? "");
      throw new Error(
        `Moved chat folder, but failed to update project membership: ${detail}`,
        { cause: err },
      );
    }
  }

  void refreshProjectTree();
}

export interface RepoDiscoveryPolicy {
  enabled: boolean;
  roots: string[];
  exclude_paths: string[];
}

export function repoDiscoveryPolicyFromConfig(
  config: unknown,
): RepoDiscoveryPolicy {
  const desktopValue =
    config && typeof config === "object"
      ? (config as { desktop?: unknown }).desktop
      : undefined;

  const desktop =
    desktopValue && typeof desktopValue === "object"
      ? (desktopValue as {
          repo_scan_enabled?: unknown;
          repo_scan_exclude_paths?: unknown;
          repo_scan_roots?: unknown;
        })
      : {};

  return {
    enabled: desktop.repo_scan_enabled !== false,
    roots: Array.isArray(desktop.repo_scan_roots)
      ? desktop.repo_scan_roots.filter(
          (value): value is string => typeof value === "string",
        )
      : [],
    exclude_paths: Array.isArray(desktop.repo_scan_exclude_paths)
      ? desktop.repo_scan_exclude_paths.filter(
          (value): value is string => typeof value === "string",
        )
      : [],
  };
}

export function repoDiscoveryPolicySignature(
  policy: RepoDiscoveryPolicy,
): string {
  return JSON.stringify(policy);
}

interface RepoScanState {
  completedSignature?: string;
  generation: number;
  // Generation of the scan showing progress. Profiles sharing one gateway count
  // generations independently, so progress lives per profile, not per gateway.
  progressGeneration?: number;
  runningSignature?: string;
}

const repoScanStates = new WeakMap<HermesGateway, Map<string, RepoScanState>>();

function repoScanStateFor(
  gateway: HermesGateway,
  profile: string,
): RepoScanState {
  let byProfile = repoScanStates.get(gateway);

  if (!byProfile) {
    byProfile = new Map();
    repoScanStates.set(gateway, byProfile);
  }

  let state = byProfile.get(profile);

  if (!state) {
    state = { generation: 0 };
    byProfile.set(profile, state);
  }

  return state;
}

function syncReposScanning(): void {
  const gateway = activeGateway();
  const states = gateway ? repoScanStates.get(gateway)?.values() : undefined;
  $reposScanning.set(
    [...(states ?? [])].some((state) => state.progressGeneration !== undefined),
  );
}

function showRepoScanProgress(state: RepoScanState, generation: number): void {
  state.progressGeneration = generation;
  syncReposScanning();
}

function endRepoScanProgress(
  state: RepoScanState,
  generation: number | undefined,
): void {
  if (state.progressGeneration === generation) {
    state.progressGeneration = undefined;
  }

  syncReposScanning();
}

$gateway.subscribe(syncReposScanning);

async function scanRemoteReposOnHost(
  context: ActiveProjectsContext,
): Promise<boolean> {
  try {
    await scanRemoteWorkspaceRepos({
      connectionId: context.connectionId,
      profile: context.profile,
    });

    return true;
  } catch (err) {
    if (!isMissingRestEndpoint(err)) {
      throw err;
    }
  }

  const discovered = await gatewayRequestOn<{
    repos?: unknown;
    discovery_policy?: unknown;
  }>(
    context.gateway,
    "projects.discover_repos",
    projectParams({ scan: true }, context.profile),
  );

  // A resolved response must be the discovery shape. Anything else (an
  // error/`accepted:false` body, or a backend that ignored `scan` and
  // returned no repo list) means the scan didn't happen — bail out without
  // touching the tree so the sidebar keeps its last known list instead of
  // being blanked back to the silent, unpopulated state of #81723.
  if (discovered?.repos === undefined) {
    markProjectsRpcFailure(
      new Error("projects.discover_repos returned no repo list"),
    );

    return false;
  }

  return true;
}

interface RepoScanJob {
  // Dedupe key: a non-forced call skips a scan already completed or running with it.
  signature: string;
  showsProgress: boolean;
  // Scan and record. False means nothing was recorded, so the tree keeps its list.
  scan: (isCurrent: () => boolean) => Promise<boolean>;
  refresh: () => Promise<void>;
  onError?: (err: unknown) => void;
}

// The one scan lifecycle for local and host-side discovery: dedupe, supersede by
// generation, progress, and a refresh only while the scan's profile is still
// focused (a stale scan must not publish into a newly focused profile).
async function runRepoScan(
  context: ActiveProjectsContext,
  force: boolean,
  job: RepoScanJob,
): Promise<void> {
  const state = repoScanStateFor(context.gateway, context.profile);

  if (
    !force &&
    (state.completedSignature === job.signature ||
      state.runningSignature === job.signature)
  ) {
    return;
  }

  const generation = ++state.generation;
  const isCurrent = () => state.generation === generation;
  state.runningSignature = job.signature;

  if (job.showsProgress) {
    showRepoScanProgress(state, generation);
  }

  try {
    if (!(await job.scan(isCurrent)) || !isCurrent()) {
      return;
    }

    state.completedSignature = job.signature;

    if (stillOnProjectsContext(context)) {
      await job.refresh();
    }
  } catch (err) {
    if (isCurrent()) {
      state.completedSignature = undefined;
    }

    job.onError?.(err);
  } finally {
    if (isCurrent()) {
      state.runningSignature = undefined;
    }

    endRepoScanProgress(state, generation);
  }
}

async function scanAndRecordRemoteRepos(force: boolean): Promise<void> {
  // On a remote/browser backend the client can't crawl the host filesystem.
  // Ask the host to scan `desktop.repo_scan_roots` via `GET /api/chat/workspaces?scan=1`
  // (falling back to `projects.discover_repos` `{ scan: true }` on older gateways),
  // then refresh the tree so scanned + session-derived + explicit repos all surface.
  let context: ActiveProjectsContext;

  try {
    context = await activeProjectsContext();
  } catch (err) {
    markProjectsRpcFailure(err);

    return;
  }

  await runRepoScan(context, force, {
    signature: "remote",
    showsProgress: true,
    scan: () => scanRemoteReposOnHost(context),
    refresh: () => refreshProjectTreeOn(context),
    onError: markProjectsRpcFailure,
  });
}

async function scanAndRecordLocalRepos(force: boolean): Promise<void> {
  let context: ActiveProjectsContext;
  let policy: RepoDiscoveryPolicy;

  try {
    context = await activeProjectsContext();
  } catch {
    return;
  }

  const scan = desktopGit()?.scanRepos;

  if (!scan) {
    return;
  }

  try {
    policy = repoDiscoveryPolicyFromConfig(
      await getHermesConfig(context.profile),
    );
  } catch {
    return;
  }

  await runRepoScan(context, force, {
    signature: repoDiscoveryPolicySignature(policy),
    showsProgress: policy.enabled,
    scan: async (isCurrent) => {
      const repos = policy.enabled
        ? await scan(policy.roots, {
            enabled: true,
            excludePaths: policy.exclude_paths,
          })
        : [];

      if (!isCurrent()) {
        return false;
      }

      await gatewayRequestOn(
        context.gateway,
        "projects.record_repos",
        projectParams({ discovery_policy: policy, repos }, context.profile),
      );

      return true;
    },
    // Re-derives the focused context, which runRepoScan has just matched to this scan's.
    refresh: refreshProjectTree,
  });
}

export async function scanAndRecordRepos(force = false): Promise<void> {
  await (isDesktopFsRemoteMode()
    ? scanAndRecordRemoteRepos(force)
    : scanAndRecordLocalRepos(force));
}

export interface CreateProjectInput {
  name: string;
  folders?: string[];
  primaryPath?: string;
  slug?: string;
  description?: string;
  icon?: string;
  color?: string;
  boardSlug?: string;
  use?: boolean;
  // Free-text project idea; written to IDEA.md at the primary folder on create.
  idea?: string;
  /** Where a "New project" DRAG dropped the project (tab-strip slot / pane
   *  edge / pane center). The completion side opens the created project's
   *  fresh session draft exactly there; absent = the plain-click behavior. */
  dropPlacement?: NewSessionPlacement;
}

// Generate a project idea via the stateless llm.oneshot RPC (inherits the live
// session's model when one exists). Returns "" on failure so the caller can just
// leave the field untouched. The "🎲" affordance in the new-project dialog.
export async function generateProjectIdea(name: string): Promise<string> {
  try {
    const res = await gatewayRequest<{ text: string }>("llm.oneshot", {
      instructions:
        "You generate a single, concrete project idea as a short IDEA.md body: a one-line summary, " +
        "then 3-5 bullet goals. No preamble, no code fences, under 120 words.",
      input: name.trim()
        ? `Project name: ${name.trim()}`
        : "Surprise me with a fun project.",
      temperature: 1.0,
    });

    return (res.text || "").trim();
  } catch {
    return "";
  }
}

// Write IDEA.md to a project's primary folder (best-effort). Routes through the
// remote-aware fs write, so it lands on the backend for a remote gateway and on
// disk locally — the project is created regardless of whether the file lands.
async function writeProjectIdea(
  folder: null | string | undefined,
  idea: string,
): Promise<void> {
  const dir = (folder || "").trim();
  const body = idea.trim();

  if (!dir || !body) {
    return;
  }

  try {
    await writeDesktopFileText(
      `${dir.replace(/[/\\]+$/, "")}/IDEA.md`,
      body.endsWith("\n") ? body : `${body}\n`,
    );
  } catch {
    // Best-effort: the project is created regardless of whether IDEA.md lands.
  }
}

// ── Optimistic cache layer ───────────────────────────────────────────────────
// The project cache (list + tree + active pointer) mutates instantly on user
// action; the write reconciles in the background and rolls the whole cache back
// on failure — the same Apollo-style layer the session list uses.

interface ProjectsSnapshot {
  projects: ProjectInfo[];
  tree: SidebarProjectTree[];
  active: null | string;
  connectionId: null | string;
}

const snapshotProjects = (): ProjectsSnapshot => ({
  projects: $projects.get(),
  tree: $projectTree.get(),
  active: $activeProjectId.get(),
  connectionId: projectTreeConnectionId,
});

const restoreProjects = ({
  projects,
  tree,
  active,
  connectionId,
}: ProjectsSnapshot): void => {
  projectTreeConnectionId = connectionId;
  $projects.set(projects);
  $projectTree.set(tree);
  $activeProjectId.set(active);
};

// Await an already-applied optimistic write; restore the snapshot if it throws.
async function persistOrRollback(
  snap: ProjectsSnapshot,
  write: () => Promise<void>,
): Promise<void> {
  try {
    await write();
  } catch (err) {
    restoreProjects(snap);
    throw err;
  }
}

const reconcileProjects = (): void => {
  void refreshProjects();
  void refreshProjectTree();
};

// Map a ProjectInfo (list shape) onto a minimal overview tree node so a created
// project paints instantly. The backend seeds each folder as an (empty) repo, so
// the next tree refresh fills in repos/counts; this is just the optimistic stub.
function projectInfoToTreeNode(project: ProjectInfo): SidebarProjectTree {
  return {
    id: project.id,
    label: project.name || project.id,
    path: project.primary_path ?? project.folders?.[0]?.path ?? null,
    color: project.color ?? null,
    icon: project.icon ?? null,
    isAuto: false,
    repos: [],
    sessionCount: 0,
    previewSessions: [],
  };
}

export async function createProject(
  input: CreateProjectInput,
): Promise<ProjectInfo | null> {
  if ($projectsRpcAvailable.get() === false) {
    throw projectsStaleBackendError();
  }

  let res: { project: ProjectInfo | null };
  let context: ActiveProjectsContext | null = null;

  try {
    // All profiles filters the sidebar, not the owner of a new project.
    // Capture the live route so reconnecting cannot retarget the write.
    context = await activeProjectsContext(writableProjectProfile());

    res = await gatewayRequestOn<{ project: ProjectInfo | null }>(
      context.gateway,
      "projects.create",
      projectParams(
        {
          name: input.name,
          folders: input.folders ?? [],
          primary_path: input.primaryPath,
          slug: input.slug,
          description: input.description,
          icon: input.icon,
          color: input.color,
          board_slug: input.boardSlug,
          use: input.use ?? false,
        },
        context.profile,
      ),
    );
  } catch (err) {
    if (isMissingRpcMethod(err)) {
      if (context && stillOnWritableProjectOwner(context)) {
        $projectsRpcAvailable.set(false);
      }

      throw projectsStaleBackendError();
    }

    throw err;
  }

  // The RPC may have created the project on A while the window moved to B.
  // The IDEA.md writer and cached/sidebar state below use the current owner;
  // publishing A's result there can overwrite B's file at the same path.
  if (!stillOnWritableProjectOwner(context)) {
    if (res.project) {
      notify({
        kind: "info",
        message: translateNow("sidebar.projects.createdInPreviousContext"),
      });
    }

    return null;
  }

  markProjectsRpcSuccess();

  // Not optimistic (the create awaits the RPC first, so there's nothing to roll
  // back): apply the server's row into the cached list + tree at once, so it
  // (and an entered scope) shows without waiting on the background refreshes
  // that reconcile counts/repos.
  const created = res.project;

  if (created) {
    if (input.idea) {
      void writeProjectIdea(
        created.primary_path ?? created.folders?.[0]?.path ?? input.primaryPath,
        input.idea,
      );
    }

    if (!$projects.get().some((proj) => proj.id === created.id)) {
      $projects.set([...$projects.get(), created]);
    }

    if (!$projectTree.get().some((node) => node.id === created.id)) {
      $projectTree.set([projectInfoToTreeNode(created), ...$projectTree.get()]);
    }

    if (input.use) {
      $activeProjectId.set(created.id);
    }

    // A "New project" DRAG created this: hand the placement to the completion
    // side so the project's fresh session draft opens exactly where it was
    // dropped (tab-strip slot / pane edge / pane center). The plain click
    // path has no placement and keeps its existing behavior.
    const rootPath =
      created.primary_path ?? created.folders?.[0]?.path ?? input.primaryPath;

    if (input.dropPlacement && rootPath) {
      $newProjectSessionRequest.set({
        path: rootPath,
        placement: input.dropPlacement,
      });
    }

    setSidebarAgentsGrouped(true);
  }

  reconcileProjects();

  return created;
}

export async function renameProject(id: string, name: string): Promise<void> {
  await updateProject(id, { name });
}

// Patch top-level project fields (name / appearance). Optimistic: the cached
// tree + list update instantly so a color/icon/name change has no round-trip
// lag; only a failed write reconciles from the server.
export async function updateProject(
  id: string,
  patch: { name?: string; color?: null | string; icon?: null | string },
): Promise<void> {
  const context = await activeProjectsContext(writableProjectProfile());
  const snap = snapshotProjects();

  $projectTree.set(
    snap.tree.map((node) =>
      node.id === id
        ? {
            ...node,
            ...(patch.name !== undefined && { label: patch.name }),
            ...(patch.color !== undefined && { color: patch.color }),
            ...(patch.icon !== undefined && { icon: patch.icon }),
          }
        : node,
    ),
  );
  $projects.set(
    snap.projects.map((proj) =>
      proj.id === id ? { ...proj, ...patch } : proj,
    ),
  );

  // Backend treats null/undefined as "leave unchanged"; "" clears (stores NULL).
  // Map explicit null → "" so "no color"/"no icon" actually clear.
  await persistOrRollback(snap, () =>
    gatewayRequestOn(
      context.gateway,
      "projects.update",
      projectParams(
        {
          id,
          ...patch,
          ...(patch.color === null && { color: "" }),
          ...(patch.icon === null && { icon: "" }),
        },
        context.profile,
      ),
    ),
  );
}

// Appearance for an AUTO (inherited git-repo) project has no projects.db row to
// write to — its id is just the repo path. So the first color/icon change ADOPTS
// the repo as a real project (folder = repo root, name = its label) carrying the
// chosen look; from then on it patches in place like any explicit project.
// Returns true when an adoption happened, so an incremental picker can close
// (the node's id changes on adopt, and a second stale write would double-create).
export async function setProjectAppearance(
  project: Pick<
    SidebarProjectTree,
    | "color"
    | "connectionId"
    | "icon"
    | "id"
    | "isAuto"
    | "label"
    | "path"
    | "profile"
  >,
  patch: { color?: null | string; icon?: null | string },
): Promise<boolean> {
  // Another gateway's project: its look is that gateway's record, never one on this window's.
  if (project.connectionId && project.path) {
    const route = {
      connectionId: project.connectionId,
      profile: project.profile || "default",
    };

    await setGatewayProjectAppearance(route, project.path, patch);

    return false;
  }

  if (!project.isAuto) {
    await updateProject(project.id, patch);

    return false;
  }

  if (!project.path) {
    return false;
  }

  await createProject({
    name: project.label,
    folders: [project.path],
    primaryPath: project.path,
    // Carry any already-set look so setting one field doesn't wipe the other.
    color: (patch.color ?? project.color) || undefined,
    icon: (patch.icon ?? project.icon) || undefined,
  });

  return true;
}

export async function addProjectFolder(
  id: string,
  path: string,
  opts: { label?: string; isPrimary?: boolean } = {},
): Promise<void> {
  const context = await activeProjectsContext(writableProjectProfile());
  const snap = snapshotProjects();
  const trimmed = path.trim();

  // Optimistic: append the folder to the cached project + reflect a primary-path
  // change on its tree node, so the dialog closes onto an updated row. The folder
  // -> repo seeding (and session regrouping) is backend-computed, so the
  // background refresh fills repos in; a failure rolls the cache back.
  if (trimmed) {
    const folder = {
      path: trimmed,
      label: opts.label ?? null,
      is_primary: opts.isPrimary ?? false,
      added_at: 0,
    };

    $projects.set(
      snap.projects.map((proj) => {
        if (proj.id !== id || proj.folders?.some((f) => f.path === trimmed)) {
          return proj;
        }

        const folders = opts.isPrimary
          ? [folder, ...proj.folders.map((f) => ({ ...f, is_primary: false }))]
          : [...proj.folders, folder];

        return {
          ...proj,
          folders,
          ...(opts.isPrimary && { primary_path: trimmed }),
        };
      }),
    );

    if (opts.isPrimary) {
      $projectTree.set(
        snap.tree.map((node) =>
          node.id === id ? { ...node, path: trimmed } : node,
        ),
      );
    }
  }

  await persistOrRollback(snap, () =>
    gatewayRequestOn(
      context.gateway,
      "projects.add_folder",
      projectParams(
        { id, path, label: opts.label, is_primary: opts.isPrimary ?? false },
        context.profile,
      ),
    ),
  );
  reconcileProjects();
}

// True when the session currently open in the main pane belongs to `projectId`.
// Used so deleting a project you have a session open from kicks you back to the
// intro draft instead of stranding you in a now-orphaned view.
function openSessionBelongsToProject(
  projectId: string,
  projects: ProjectInfo[],
): boolean {
  const openId = $selectedStoredSessionId.get();

  if (!openId) {
    return false;
  }

  const open = $sessions.get().find((s) => sessionMatchesStoredId(s, openId));

  return Boolean(
    open &&
    liveSessionProjectId(open, projects, $projectOwnerBySessionId.get()) ===
      projectId,
  );
}

// Optimistic: drop the project from the cached tree + list the instant it's
// clicked (the entered-scope effect exits if you deleted the project you were
// inside), reconciling from the server payload. A failed delete restores both.
export async function deleteProject(id: string): Promise<void> {
  const context = await activeProjectsContext(writableProjectProfile());
  const snap = snapshotProjects();
  // Capture membership BEFORE removal — the project's folders (which determine
  // ownership) are gone once it's dropped from the cache.
  const kickToIntro = openSessionBelongsToProject(id, snap.projects);

  $projects.set(snap.projects.filter((project) => project.id !== id));
  $projectTree.set(snap.tree.filter((node) => node.id !== id));

  if (snap.active === id) {
    $activeProjectId.set(null);
  }

  // The open session's project is gone — reset to the intro draft (the session
  // itself survives; it just falls back to Recents).
  if (kickToIntro) {
    requestFreshSession();
  }

  await persistOrRollback(snap, async () => {
    applyPayload(
      await gatewayRequestOn<ProjectsPayload>(
        context.gateway,
        "projects.delete",
        projectParams({ id }, context.profile),
      ),
    );
  });
  void refreshProjectTree();
}

export async function setActiveProject(id: null | string): Promise<void> {
  const context = await activeProjectsContext(writableProjectProfile());

  const res = await gatewayRequestOn<{ active_id: null | string }>(
    context.gateway,
    "projects.set_active",
    projectParams({ id }, context.profile),
  );

  $activeProjectId.set(res.active_id ?? null);
}

// ── Project management dialog ────────────────────────────────────────────────
// A single dialog mounted in the sidebar reads this atom, so a project node's
// menu can open create / rename / add-folder flows without prop threading
// (mirrors $profileCreateRequest).
export interface ProjectDialogState {
  mode: "add-folder" | "create" | "rename";
  projectId?: string;
  name?: string;
}

export const $projectDialog = atom<null | ProjectDialogState>(null);

export function openProjectCreate(): void {
  if ($projectsRpcAvailable.get() === false) {
    notify({
      kind: "warning",
      message: translateNow("sidebar.projects.staleBackend"),
    });

    return;
  }

  $projectDialog.set({ mode: "create" });
}

/** Clear the armed "New project" drag placement — on dialog close, so a later
 *  plain-click create can never inherit a stale arm. */
export function clearNewProjectDropPlacement(): void {
  $newProjectDropPlacement.set(null);
}

export function openProjectRename(project: { id: string; name: string }): void {
  $projectDialog.set({
    mode: "rename",
    name: project.name,
    projectId: project.id,
  });
}

export function openProjectAddFolder(project: {
  id: string;
  name: string;
}): void {
  $projectDialog.set({
    mode: "add-folder",
    name: project.name,
    projectId: project.id,
  });
}

export function closeProjectDialog(): void {
  $projectDialog.set(null);
}

// ── Git-driven worktrees ("Start work") ─────────────────────────────────────
// Bumped after a `git worktree add`/`remove` so the sidebar's worktree-list
// probe (useRepoWorktreeMap) refetches and the new/removed lane shows at once,
// instead of waiting for the next scope change.
export const $worktreeRefreshToken = atom(0);
const bumpWorktrees = () =>
  $worktreeRefreshToken.set($worktreeRefreshToken.get() + 1);

// Re-run the visual `git worktree list` probe without the heavy projects.tree
// scan. Desktop-initiated add/remove already bumps the token inline; this is for
// OUT-OF-BAND changes the renderer can't see: the agent runs `git worktree
// add/remove` in the terminal during a turn, or an external terminal mutates the
// repo while the window was away. The probe is per-repo and bounded, so the
// caller (a settled turn / window refocus) can re-sync the worktree lanes
// cheaply, the same way a git GUI refreshes its tree on focus.
export function refreshWorktrees(): void {
  bumpWorktrees();
}

// A repo another gateway owns is on that machine: its git, never this window's.
const gitFor = (owner?: GitOwnerRoute) =>
  owner ? desktopGitFor(owner) : desktopGit();

// Spin up a fresh worktree the lightest way (`git worktree add -b`) under the
// repo, returning where Hermes should start working. Git is the source of
// truth; the caller starts a session in the returned path. On a nearly full
// disk both git paths refuse; the user may create it anyway (null on Cancel).
export async function startWorkInRepo(
  repoPath: string,
  options?: HermesWorktreeAddOptions,
  owner?: GitOwnerRoute,
): Promise<null | { path: string; branch: string }> {
  const git = gitFor(owner);

  if (!git || !repoPath) {
    return null;
  }

  let result;

  try {
    result = await git.worktreeAdd(repoPath, options);
  } catch (err) {
    const lowDisk = worktreeLowDiskOf(err);

    if (lowDisk) {
      result = await confirmLowDiskRetry(lowDisk, () =>
        git.worktreeAdd(repoPath, { ...options, ignoreDiskSpace: true }),
      );
    } else if (
      (owner || isDesktopFsRemoteMode()) &&
      isMissingRestEndpoint(err)
    ) {
      // Capability gate (#81724): a remote gateway serves worktree ops via the
      // backend's /api/git mirror, and an older backend may predate it. The raw
      // failure ("Expected JSON … but got HTML" / a bare 404) reads like a git
      // error — name the real remedy instead of degrading silently.
      throw new Error(translateNow("sidebar.projects.worktreeStaleBackend"));
    } else {
      throw err;
    }
  }

  if (!result) {
    return null;
  }

  bumpWorktrees();
  notifyWorktreeInputs(result.includes);

  return { branch: result.branch, path: result.path };
}

// The new tree is a valid checkout but may lack the ignored inputs its tests
// need (`.worktreeinclude`): say which are absent and which were held back.
function notifyWorktreeInputs(includes?: HermesWorktreeInclude[]): void {
  const paths = (action: HermesWorktreeInclude["action"]) =>
    (includes ?? [])
      .filter((item) => item.action === action)
      .map((item) => item.path);

  const missing = paths("missing");
  const review = paths("review");

  if (missing.length) {
    notify({
      kind: "warning",
      message: translateNow(
        "sidebar.projects.worktreeInputsMissing",
        missing.join(", "),
      ),
    });
  }

  if (review.length) {
    notify({
      kind: "warning",
      message: translateNow(
        "sidebar.projects.worktreeInputsReview",
        review.join(", "),
      ),
    });
  }
}

// Branches for the composer's "convert a branch into a worktree" picker: the
// local heads, plus the remote-tracking refs that have no local branch yet. A
// teammate's branch is therefore reachable, and the user does not check it out
// by hand first.
// Empty on a non-repo. On a remote gateway the list comes from the backend's
// /api/git/branches mirror, so it acts on the repo where sessions actually run.
export async function listRepoBranches(
  repoPath: string,
  owner?: GitOwnerRoute,
): Promise<HermesGitBranch[]> {
  const git = gitFor(owner);

  if (!git?.branchList || !repoPath) {
    return [];
  }

  return git.branchList(repoPath);
}

// Local + remote-tracking branches for the base-branch picker in the
// new-worktree dialog. The remote default (origin/HEAD) is flagged so the
// UI can preselect it. Empty on a non-repo; remote gateways serve it from the
// backend's /api/git/base-branches mirror.
export async function listBaseBranches(
  repoPath: string,
  owner?: GitOwnerRoute,
): Promise<HermesGitBaseBranch[]> {
  const git = gitFor(owner);

  if (!git?.baseBranchList || !repoPath) {
    return [];
  }

  return git.baseBranchList(repoPath);
}

export async function switchBranchInRepo(
  repoPath: string,
  branch: string,
  owner?: GitOwnerRoute,
): Promise<void> {
  const git = gitFor(owner);

  if (!git || !repoPath || !branch.trim()) {
    return;
  }

  await git.branchSwitch(repoPath, branch);
  bumpWorktrees();
}

// A composer-driven "branch off into a new worktree" hand-off. The composer
// owns the typed draft; the chat controller owns session lifecycle. The composer
// creates the worktree (startWorkInRepo), then fires this so the controller opens
// a fresh session in that worktree and prefills the draft that kicked off the
// task. A monotonic token lets a rapid second request re-fire the controller's
// effect even if the path repeats.
export interface StartWorkSessionRequest {
  draft?: string;
  /** Stack the fresh session as a tab when main already holds a chat (palette/⌘O opens-from-nowhere). */
  openTab?: boolean;
  /** The gateway the worktree was made on, when it is not the window's: the session starts there. */
  owner?: GitOwnerRoute;
  /** `null` = Home: a session with no folder. */
  path: null | string;
  token: number;
}

export const $startWorkSessionRequest = atom<StartWorkSessionRequest | null>(
  null,
);

// ── "New project" drag placement ─────────────────────────────────────────────
// Dragging the project-overview header's "New project" + onto a chat zone arms
// WHERE the project should start; the dialog flow consumes it on create. Two
// atoms, mirroring $startWorkSessionRequest's token pattern:
//
// - `$newProjectDropPlacement` holds the last armed placement while the
//   project dialog is open. The dialog submit reads it when its `createProject`
//   succeeds and forwards it as `CreateProjectInput.dropPlacement`. Cleared on
//   dialog close so a later plain-click create never inherits a stale arm.
// - `$newProjectSessionRequest` is the consume-once completion signal: the
//   controller effect (ContribWiring) watches it, opens the created project's
//   fresh session draft at the recorded anchor/slot, and drops the request.
export const $newProjectDropPlacement = atom<NewSessionPlacement | null>(null);

export interface NewProjectSessionRequest {
  /** The created project's root cwd — the fresh draft starts here. */
  path: string;
  placement: NewSessionPlacement;
}

export const $newProjectSessionRequest = atom<NewProjectSessionRequest | null>(
  null,
);

// The "make a new worktree" intent, from the keyboard or a menu. One dialog is
// mounted, in the sidebar beside ProjectDialog, and it reads this atom. This
// mirrors $projectDialog. This atom was a monotonic token that every mounted
// coding rail subscribed to. N composers on screen therefore gave N stacked
// dialogs for one ⌘⇧B, and the dialog the user dismissed showed an identical
// empty one behind it. One mount cannot double-open.
//
// `repoPath` is resolved when the dialog opens (see resolveWorktreeRepoPath).
// It is not read from the rail that received the key, so the dialog always
// targets the surface the user looks at.
export interface WorktreeDialogState {
  repoPath: string;
  /** The base branch selected in a "branch off from X" menu. */
  base?: string;
  /** The gateway owning `repoPath` when it is another gateway's project: git runs there. */
  owner?: GitOwnerRoute;
}

export const $worktreeDialog = atom<null | WorktreeDialogState>(null);

export function closeWorktreeDialog(): void {
  $worktreeDialog.set(null);
}

let startWorkToken = 0;

export function requestStartWorkSession(
  path: string,
  draft?: string,
  options?: { openTab?: boolean; owner?: GitOwnerRoute },
): void {
  const target = path.trim();

  if (!target) {
    return;
  }

  startWorkToken += 1;
  $startWorkSessionRequest.set({
    draft: draft?.trim() || undefined,
    openTab: options?.openTab || undefined,
    owner: options?.owner,
    path: target,
    token: startWorkToken,
  });
}

/** Start a fresh session in Home (no folder / cwd), the same path as the sidebar Home row's "+". */
export function requestStartHomeSession(options?: { openTab?: boolean }): void {
  startWorkToken += 1;
  $startWorkSessionRequest.set({
    openTab: options?.openTab || undefined,
    path: null,
    token: startWorkToken,
  });
}

export async function removeWorktreePath(
  repoPath: string,
  worktreePath: string,
  options?: { force?: boolean },
  owner?: GitOwnerRoute,
): Promise<void> {
  const git = gitFor(owner);

  if (!git) {
    return;
  }

  await git.worktreeRemove(repoPath, worktreePath, options);
  bumpWorktrees();
}

// Reveal a project/worktree path in the OS file manager (git-GUI standard).
// Routes through `revealFile` so a path that is not on this computer toasts
// instead of silently showing nothing.
export async function revealPath(path: null | string): Promise<void> {
  if (path) {
    await revealFile(path);
  }
}

// Copy a path to the clipboard (git-GUI standard).
export async function copyPath(path: null | string): Promise<void> {
  if (path) {
    await window.hermesDesktop?.writeClipboard?.(path);
  }
}

// Add every picked folder to an existing project in one action. Folders the
// project already has — or repeats within the pick itself — are skipped, so
// a multi-select never writes duplicate rows (#68741).
export async function addProjectFolders(
  id: string,
  paths: string[],
): Promise<void> {
  const existing = new Set(
    $projects
      .get()
      .find((proj) => proj.id === id)
      ?.folders?.map((folder) => folder.path) ?? [],
  );

  for (const path of new Set(
    paths.map((path) => path.trim()).filter(Boolean),
  )) {
    if (existing.has(path)) {
      continue;
    }

    await addProjectFolder(id, path);
  }
}

// ⌘O / palette "Open folder…": open a folder AS a project, upserting. A folder
// already covered by a project (explicit or auto) just enters it; anything else
// becomes a new project named after the folder. Either way the sidebar scopes
// to the project and a fresh session draft lands anchored at the folder — the
// one-keystroke version of new project → enter → new session. Like goToProject,
// this is an open-from-nowhere: an occupied main gets a stacked tab, not stolen.
export async function openFolderAsProject(dir?: string): Promise<void> {
  const target = (dir ?? (await pickProjectFolder()) ?? "").trim();

  if (!target) {
    return;
  }

  // Refresh first so the membership check runs against live truth — a repo
  // cloned since the last scan should enter its auto project, not double-create.
  await refreshProjectTree();

  const existing = projectIdForCwd(target);

  if (existing) {
    setSidebarAgentsGrouped(true);
    enterProject(existing);
  } else {
    const name =
      target
        .replace(/[/\\]+$/, "")
        .split(/[/\\]/)
        .pop() || target;

    try {
      const created = await createProject({
        name,
        folders: [target],
        primaryPath: target,
        use: true,
      });

      if (created) {
        enterProject(created.id);
      }
    } catch (err) {
      // Stale backend (no projects.* RPC) or a failed write: still open the
      // folder as a plain workspace session below — the project row can wait.
      notify({
        kind: "warning",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }

  requestStartWorkSession(target, undefined, { openTab: true });
}
