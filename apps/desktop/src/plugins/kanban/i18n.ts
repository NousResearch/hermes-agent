/**
 * Plugin-scoped i18n for kanban — bundles shipped under the plugin id via
 * ctx.i18n.register (#67303), never touching core en.ts. usePluginI18n('kanban')
 * returns a stringly-typed t(key, …); `useKanban()` binds it to the message
 * SHAPE so components keep typed `k.newTask` / `k.moveTo(label)` access.
 */

import { type PluginLocaleBundles, type PluginTranslate, usePluginI18n } from '@hermes/plugin-sdk'
import { useMemo } from 'react'

import type { MINUTE_FACTS, MINUTE_FILES } from './types'

type MinuteMessages = {
  minuteFiles: Record<(typeof MINUTE_FILES)[number], string>
  progress: (n: number) => string
  progressHelp: string
  recentResults: string
  showAllResults: string
  minute: Record<(typeof MINUTE_FACTS)[number], (n: number, total: number) => string>
}

type KanbanMessages = MinuteMessages & {
  nav: string
  openBoard: string
  /** Command label — shows in the ⌘K palette AND as the keybind panel row,
   *  so it carries the "Kanban: " prefix the palette convention wants. */
  newTaskCommand: string
  countTip: (running: number, ready: number) => string
  col: Record<
    'archived' | 'blocked' | 'done' | 'ready' | 'review' | 'running' | 'scheduled' | 'todo' | 'triage',
    { label: string; help: string }
  >
  locked: { review: string; running: string; scheduled: string }
  arcRunning: string
  arcStale: string
  title: string
  orchestrationSettings: string
  newTask: string
  filterCards: string
  noMatch: string
  noTasks: string
  open: string
  select: (modifier: string) => string
  deselect: string
  moveTo: (label: string) => string
  delete: string
  reviewChecking: string
  attachedTip: (name: string) => string
  orchestratorTip: (name: string) => string
  autoAssignTip: (name: string) => string
  wontRun: string
  wontRunTip: string
  noHeartbeat: string
  expand: (label: string) => string
  collapse: (label: string) => string
  newTaskIn: (label: string) => string
  empty: string
  unassigned: string
  filters: string
  allProfiles: string
  allTenants: string
  showArchived: string
  groupRunning: string
  nSelected: (n: number) => string
  moveToShort: string
  assign: string
  unassignAction: string
  archive: string
  clearSelection: string
  refused: string
  bulkFailed: (failed: number, total: number, err: string) => string
  titlePlaceholderTriage: string
  titlePlaceholder: string
  descPlaceholder: string
  priority: string
  workspace: string
  boardDefaultSuffix: string
  workspaceOverride: string
  model: string
  modelInherit: string
  modelClear: string
  modelHint: string
  workspaceInherit: string
  workspaceInheritDir: (dir: string) => string
  workspaceInheritGeneric: string
  assignee: string
  defaultOption: (name: string) => string
  parkedOption: string
  skills: string
  skillsPlaceholder: string
  parent: string
  noParent: string
  goalMode: string
  creating: string
  createTask: string
  cancel: string
  save: string
  estimate: string
  estimateEffort: string
  estimating: string
  reEstimate: string
  makesModelCall: string
  estimateTip: string
  estimateTipLong: string
  roughEstimate: string
  tokUnit: string
  couldNotEstimate: string
  complexity: Record<'L' | 'M' | 'S', string>
  introBody: string
  introGotIt: string
  // drawer — activity prose
  evtCreated: (where: string, assignee: string) => string
  evtMovedTo: (col: string) => string
  evtCardReopened: (card: string) => string
  evtAssignedTo: (assignee: string) => string
  evtUnassigned: string
  evtCommentBy: (author: string) => string
  evtClaimedReview: string
  evtClaimedWorker: string
  evtWorkerStarted: string
  evtCompleted: string
  evtBlocked: string
  evtUnblocked: (col: string) => string
  evtReclaimed: string
  evtSpecified: string
  evtPromoted: string
  evtScheduled: string
  evtArchived: string
  evtReprioritized: (priority: string) => string
  evtClaimExtended: string
  evtNotStartedYet: string
  evtWorkspaceBusy: (card: string) => string
  evtProgress: string
  evtSessionOpened: string
  evtWorkerReady: string
  evtSessionEnded: string
  evtTemporaryWorkspace: string
  evtUnfinished: string
  evtCrashed: string
  evtTimedOut: string
  evtGaveUp: string
  evtWaits: string
  evtWaitsOn: (card: string) => string
  evtLinked: (card: string) => string
  evtUnlinked: (card: string) => string
  evtRunsAgain: (card: string) => string
  evtAttached: string
  evtEdited: string
  evtModelSet: (model: string) => string
  evtModelCleared: string
  evtEffortSet: (effort: string) => string
  evtEffortCleared: string
  evtReviewRequested: string
  evtChangesRequested: string
  evtReviewReopened: string
  evtBlockLoop: (col: string) => string
  evtReviewPaused: string
  evtExitCode: (code: string) => string
  evtSignal: (signal: string) => string
  evtTimeLimit: (ran: string, limit: string) => string
  evtSplitFailed: string
  evtNoProfile: (name: string) => string
  someone: string
  // drawer — meta + sections
  metaPriority: string
  metaTenant: string
  metaCreatedBy: string
  metaCreated: string
  metaWorkerPid: string
  /** #124391 — blocked-card detail: why it blocked and what it cost. */
  blockKindTip: (kind: string) => string
  blockReason: string
  blockRecurrences: string
  blockRecurrencesTip: string
  consecutiveFailures: string
  lastFailureError: string
  unblockedMessage: (id: string) => string
  readyUnassignedTitle: string
  readyUnassignedBody: string
  diagnosticsN: (n: number) => string
  commandCopied: string
  description: string
  editDescription: string
  cancelEdit: string
  noDescription: string
  result: string
  latestSummary: string
  dependencies: string
  blockedBy: string
  blocks: string
  comments: (n: number) => string
  commentsHelpRunning: string
  commentsHelp: string
  send: string
  comment: string
  messageWorker: string
  addComment: string
  deliveredLive: string
  requeueWithNote: string
  notePosted: string
  activity: (n: number) => string
  runs: (n: number) => string
  workerLog: string
  workerLogTail: string
  attachments: (n: number) => string
  noAttachments: string
  uploadAttachment: string
  taskActions: string
  copyTaskId: string
  copyTitle: string
  copiedId: (id: string) => string
  copiedTitle: string
  close: string
  working: string
  // board switcher
  board: string
  newBoard: string
  /** Tooltip on the page-header trigger — names the ACTION, since the visible
   *  text is the board's own name and reads as a static label otherwise. */
  switchBoard: string
  pinBoard: string
  unpinBoard: string
  /** Accessible name of the pinned-tab strip. */
  pinnedBoards: string
  pinnedBoardsHint: string
  newBoardDots: string
  // Menu labels are bare verbs — the board they act on is the one named in the
  // switcher's trigger. The nouns come back for the native file-dialog and
  // in-app dialog titles, which stand alone.
  exportDots: string
  importDots: string
  renameDots: string
  settingsDots: string
  exportBoardTitle: string
  importBoardTitle: string
  boardExported: (path: string) => string
  boardImported: (name: string) => string
  boardImportedAs: (slug: string) => string
  renameBoardTitle: string
  deleteBoardTitle: (name: string) => string
  deleteBoardConfirm: string
  boardArchived: (path: string) => string
  boardSettingsFor: (name: string) => string
  projectOwnerMissing: (agent: string) => string
  name: string
  boardNamePlaceholder: string
  slug: (slug: string) => string
  project: string
  noProject: string
  projectHintPre: string
  projectHintCmd: string
  createBoard: string
  // orchestration
  orchestratorProfile: string
  defaultAssignee: string
  defaultParen: string
  autoDecompose: string
  profileDescriptions: string
  profileDescriptionsHint: string
  profileGoodAt: string
  auto: string
  // native/toast notifications for terminal worker events (completion-notify)
  notify: {
    completedTitle: string
    blockedTitle: string
    blockLoopTitle: string
    gaveUpTitle: string
    /** Body for gave_up — the raw worker error rides in the toast `detail`. */
    gaveUpBody: string
    crashedTitle: string
    timedOutTitle: string
    openKanban: string
    artifacts: (n: number) => string
  }
}

export const en: KanbanMessages = {
  nav: 'Kanban',
  openBoard: 'Kanban: Open board',
  newTaskCommand: 'Kanban: New task',
  countTip: (running, ready) => `Kanban — ${running} running, ${ready} ready`,
  col: {
    triage: { label: 'Triage', help: 'Raw ideas — a specifier fleshes out the spec.' },
    todo: { label: 'Todo', help: 'Waiting on dependencies, or unassigned.' },
    scheduled: { label: 'Scheduled', help: 'Waiting for a scheduled time to arrive.' },
    ready: { label: 'Ready', help: 'Dependencies satisfied — assign a profile and the dispatcher runs it.' },
    running: { label: 'Running', help: 'Claimed by a worker — an agent is on it. Set by the dispatcher.' },
    blocked: { label: 'Blocked', help: 'The worker asked for human input.' },
    review: { label: 'Review', help: 'A review agent is checking the work. Set by the dispatcher.' },
    done: { label: 'Done', help: 'Completed; dependent children become ready.' },
    archived: { label: 'Archived', help: 'Hidden from the default board view.' }
  },
  locked: {
    review: 'Review is entered by the dispatcher when a review agent takes the card.',
    running: 'Running is set by the dispatcher when a worker claims the card.',
    scheduled: 'Scheduled needs a wake-up time — agents set it; it can’t be dragged into.'
  },
  arcRunning: 'An agent is working on this now.',
  arcStale: 'Claimed, but no worker heartbeat for 2+ minutes — the dispatcher will reclaim it.',
  title: 'Kanban',
  orchestrationSettings: 'Orchestration settings',
  newTask: 'New task',
  filterCards: 'Filter cards…',
  noMatch: 'No tasks match the filters',
  noTasks: 'No tasks on this board',
  open: 'Open',
  select: modifier => `Select (${modifier}-click)`,
  deselect: 'Deselect',
  moveTo: label => `Move to ${label}`,
  delete: 'Delete',
  reviewChecking: 'A review agent is checking the completed work.',
  attachedTip: name => `${name} is attached — the dispatcher hands this over on its next tick (≤1m).`,
  orchestratorTip: name => `${name} (the orchestrator) picks this up on the next tick and writes the spec.`,
  autoAssignTip: name => `Auto-assigns to “${name}” (kanban.default_assignee) on the next dispatch tick.`,
  wontRun: "won't run",
  wontRunTip:
    'Ready cards only run once a profile is assigned. Open the card and set an assignee, or configure a default assignee in orchestration settings.',
  noHeartbeat: 'no heartbeat',
  expand: label => `Expand ${label}`,
  collapse: label => `Collapse ${label}`,
  newTaskIn: label => `New task in ${label}`,
  empty: 'Empty',
  unassigned: 'unassigned',
  filters: 'Filters',
  allProfiles: 'All profiles',
  allTenants: 'All tenants',
  showArchived: 'Show archived',
  groupRunning: 'Group Running by profile',
  nSelected: n => `${n} selected`,
  moveToShort: 'Move to',
  assign: 'Assign',
  unassignAction: 'Unassign',
  archive: 'Archive',
  clearSelection: 'Clear selection (Esc)',
  refused: 'refused',
  bulkFailed: (failed, total, err) => `${failed} of ${total} failed — ${err}. Failed cards stay selected.`,
  titlePlaceholderTriage: 'Rough idea — a specifier will flesh it out',
  titlePlaceholder: 'Title',
  descPlaceholder: 'Description (optional)',
  priority: 'Priority',
  workspace: 'Workspace',
  boardDefaultSuffix: ' · board default',
  workspaceOverride: 'Workspace path (optional override)',
  model: 'Model',
  modelInherit: 'Profile default',
  modelClear: 'Clear model override',
  modelHint: 'Runs this task on a specific model and thinking depth. Unset uses the assigned profile’s own.',
  workspaceInherit: 'Inherits the board’s project directory',
  workspaceInheritDir: dir => `Leave empty to inherit ${dir}`,
  workspaceInheritGeneric: 'Leave empty to inherit the board’s project directory.',
  assignee: 'Assignee',
  defaultOption: name => `${name} (default)`,
  parkedOption: "unassigned (parked — won't run)",
  skills: 'Skills (comma-separated)',
  skillsPlaceholder: 'translation, github',
  parent: "Parent (blocks until it's done)",
  noParent: '— no parent —',
  goalMode: "Goal mode (worker loops until a judge agrees it's done)",
  creating: 'Creating…',
  createTask: 'Create task',
  cancel: 'Cancel',
  save: 'Save',
  estimate: 'Estimate',
  estimateEffort: 'Estimate effort',
  estimating: 'Estimating…',
  reEstimate: 'Re-estimate',
  makesModelCall: 'makes a model call',
  estimateTip: 'Rough token + complexity estimate from the auxiliary model — makes a model call.',
  estimateTipLong: 'Runs a quick auxiliary-model call to estimate tokens + complexity. A rough guide, not a bill.',
  roughEstimate: 'Rough estimate',
  tokUnit: 'tok',
  couldNotEstimate: 'Could not estimate',
  complexity: { S: 'Small', M: 'Medium', L: 'Large' },
  introBody:
    'You don’t run the cards — agents do. Put a card in Ready with an assignee and an agent picks it up within a minute. No assignee, no run. Triage: an agent rewrites the idea into a proper task first. Todo: waiting on other cards. Scheduled: waiting on a timer. Running and Review: the agents’ lanes, hands off. Blocked: it’s waiting on you. Results come back on the card.',
  introGotIt: 'Got it',
  evtCreated: (where, assignee) =>
    `created${where ? ` in ${where}` : ''}${assignee ? ` · assigned to ${assignee}` : ''}`,
  evtMovedTo: col => `moved to ${col}`,
  evtCardReopened: card => `${card} reopened`,
  evtAssignedTo: assignee => `assigned to ${assignee}`,
  evtUnassigned: 'unassigned',
  evtCommentBy: author => `comment by ${author}`,
  evtClaimedReview: 'claimed by a review agent',
  evtClaimedWorker: 'claimed by a worker',
  evtWorkerStarted: 'worker started',
  evtCompleted: 'completed',
  evtBlocked: 'blocked — needs human input',
  evtUnblocked: col => `unblocked${col ? ` → ${col}` : ' → Ready'}`,
  evtReclaimed: 'reclaimed — returned to the queue',
  evtSpecified: 'spec written by the triage agent',
  evtPromoted: 'dependencies done — promoted to Ready',
  evtScheduled: 'scheduled for later',
  evtArchived: 'archived',
  evtReprioritized: priority => `priority set to ${priority}`,
  evtClaimExtended: 'worker still running — given more time',
  evtNotStartedYet: 'could not start yet',
  evtWorkspaceBusy: card => `could not start yet — ${card} is using the workspace`,
  evtProgress: 'progress',
  evtSessionOpened: 'worker session opened',
  evtWorkerReady: 'worker ready',
  evtSessionEnded: 'worker session ended',
  evtTemporaryWorkspace: 'temporary workspace — deleted when the task completes',
  evtUnfinished: 'worker stopped without finishing the card',
  evtCrashed: 'worker crashed',
  evtTimedOut: 'worker ran out of time',
  evtGaveUp: 'stopped retrying — needs human input',
  evtWaits: 'waiting on another card',
  evtWaitsOn: card => `waiting on ${card}`,
  evtLinked: card => `now depends on ${card}`,
  evtUnlinked: card => `no longer depends on ${card}`,
  evtRunsAgain: card => `${card} was reopened — this card has to run again`,
  evtAttached: 'file attached',
  evtEdited: 'details edited',
  evtModelSet: model => `model set to ${model}`,
  evtModelCleared: 'model set to the profile default',
  evtEffortSet: effort => `thinking depth set to ${effort}`,
  evtEffortCleared: 'thinking depth set to the profile default',
  evtReviewRequested: 'sent to review',
  evtChangesRequested: 'changes requested',
  evtReviewReopened: 'sent back from review',
  evtBlockLoop: col => `blocked again — moved to ${col}`,
  evtReviewPaused: 'review paused — a card it depends on was reopened',
  evtExitCode: code => `exit code ${code}`,
  evtSignal: signal => `killed by signal ${signal}`,
  evtTimeLimit: (ran, limit) => `ran ${ran} s, limit ${limit} s`,
  evtSplitFailed: 'could not be planned automatically',
  evtNoProfile: name => `not started — no profile named ${name}`,
  someone: 'someone',
  metaPriority: 'Priority',
  metaTenant: 'Tenant',
  metaCreatedBy: 'Created by',
  metaCreated: 'Created',
  metaWorkerPid: 'Worker pid',
  blockKindTip: kind =>
    kind === 'needs_input'
      ? 'The worker asked for human input.'
      : kind === 'capability'
        ? 'The worker hit a capability wall it cannot get past.'
        : kind === 'transient'
          ? 'The worker failed on a transient error.'
          : 'The worker reported a dependency it must wait on.',
  blockReason: 'Block kind',
  blockRecurrences: 'Block recurrences',
  blockRecurrencesTip: 'Times this task re-blocked for the same reason after a human unblock.',
  consecutiveFailures: 'Consecutive failures',
  lastFailureError: 'Last failure',
  unblockedMessage: id => `Unblocked ${id}. Task is ready for the next tick.`,
  readyUnassignedTitle: 'Ready, but unassigned — this card will never run.',
  readyUnassignedBody:
    'The dispatcher only claims Ready cards that have an assignee. Pick a profile in the Assignee field above (or set a default assignee in the orchestration settings) and it runs within a minute.',
  diagnosticsN: n => `Diagnostics · ${n}`,
  commandCopied: 'Command copied',
  description: 'Description',
  editDescription: 'Edit description',
  cancelEdit: 'Cancel edit',
  noDescription: 'No description yet.',
  result: 'Result',
  latestSummary: 'Latest summary',
  dependencies: 'Dependencies',
  blockedBy: 'Blocked by',
  blocks: 'Blocks',
  comments: n => `Comments · ${n}`,
  commentsHelpRunning:
    'This task is running. Your note is folded into the worker’s current turn within a few seconds — no block/unblock dance. “Requeue with note” instead restarts the task from scratch with your note in context.',
  commentsHelp:
    'Comments are added to the task thread. When a worker picks the task up it reads them as part of its context.',
  send: 'Send',
  comment: 'Comment',
  messageWorker: 'Message the running worker…',
  addComment: 'Add a comment…',
  deliveredLive: 'Delivered to the running worker within a few seconds.',
  requeueWithNote: 'Requeue with note',
  notePosted: 'Note posted — worker requeued',
  activity: n => `Activity · ${n}`,
  runs: n => `Runs · ${n}`,
  progress: n => `Progress · ${n}`,
  progressHelp: 'Results from the last 100 messages of the latest run, grouped by minute. Newest first, in local time.',
  recentResults: 'Recent results',
  showAllResults: 'Show all',
  minuteFiles: {
    failed: 'Error in',
    changed: 'Edited',
    created: 'Created',
    deleted: 'Deleted',
    read: 'Read',
    matches: 'Matches in'
  },
  minute: {
    openParents: n => (n === 1 ? 'Checked card awaits 1 prerequisite' : `Checked card awaits ${n} prerequisites`),
    blocked: () => 'Card blocked',
    cardDone: () => 'Card completed',
    commented: n => (n === 1 ? 'Comment posted' : `${n} comments posted`),
    subtasksDone: n => (n === 1 ? '1 subtask completed' : `${n} subtasks completed`),
    subtasksFailed: n => (n === 1 ? '1 subtask failed' : `${n} subtasks failed`),
    committed: n => (n === 1 ? 'Commit created' : `${n} commits created`),
    diffFiles: n => (n === 1 ? '1 file in diff' : `${n} files in diff`),
    consoleErrors: (n, w) =>
      n || w
        ? `Console · ${n} ${n === 1 ? 'error' : 'errors'}, ${w} ${w === 1 ? 'warning' : 'warnings'}`
        : 'Console clear',
    elements: n => (n === 1 ? '1 matching element' : `${n} matching elements`),
    screenshots: n => (n === 1 ? 'Screenshot captured' : `${n} screenshots captured`),
    sources: n => (n === 1 ? '1 web result' : `${n} web results`),
    lintFailed: () => 'Lint failed',
    failed: n => (n === 1 ? '1 test failed' : `${n} tests failed`),
    buildFailed: () => 'Build failed',
    errors: n => (n === 1 ? '1 error' : `${n} errors`),
    passed: n => (n === 1 ? '1 test passed' : `${n} tests passed`),
    built: () => 'Build succeeded',
    changed: n => (n === 1 ? '1 edit made' : `${n} edits made`),
    completed: (n, total) => `${n} of ${total} steps done`,
    delegated: n => (n === 1 ? '1 task delegated' : `${n} tasks delegated`),
    inspected: n => (n === 1 ? '1 visual check' : `${n} visual checks`),
    matches: n => (n === 1 ? '1 match found' : `${n} matches found`),
    read: n => (n === 1 ? '1 file read' : `${n} files read`),
    researched: n => (n === 1 ? '1 page consulted' : `${n} pages consulted`),
    searched: n => (n === 1 ? '1 search' : `${n} searches`),
    reviewed: () => 'Reviewed context'
  },
  workerLog: 'Worker log',
  workerLogTail: 'Worker log · tail',
  attachments: n => `Attachments · ${n}`,
  noAttachments: 'No attachments yet.',
  uploadAttachment: 'Upload attachment',
  taskActions: 'Task actions',
  copyTaskId: 'Copy task id',
  copyTitle: 'Copy title',
  copiedId: id => `Copied ${id}`,
  copiedTitle: 'Copied title',
  close: 'Close',
  working: 'working',
  board: 'Board',
  newBoard: 'New board',
  switchBoard: 'Switch board',
  pinBoard: 'Pin board',
  unpinBoard: 'Unpin board',
  pinnedBoards: 'Pinned boards',
  pinnedBoardsHint: 'Drag to reorder, or press Alt + Left/Right',
  newBoardDots: 'New board…',
  exportDots: 'Export…',
  importDots: 'Import…',
  renameDots: 'Rename…',
  settingsDots: 'Settings…',
  exportBoardTitle: 'Export board…',
  importBoardTitle: 'Import board…',
  boardExported: path => `Board exported to ${path}`,
  boardImported: name => `Imported ${name}`,
  boardImportedAs: slug => `That name was taken — imported as ${slug}`,
  renameBoardTitle: 'Rename board',
  deleteBoardTitle: name => `Delete "${name}"?`,
  deleteBoardConfirm: 'The board is archived, not erased — its tasks and attachments stay on disk and can be restored.',
  boardArchived: path => `Board archived to ${path}`,
  boardSettingsFor: name => `Board settings — ${name}`,
  projectOwnerMissing: agent =>
    `This board's project belonged to agent “${agent}”, which no longer has it. New tasks are refused until you pick a project here.`,
  name: 'Name',
  boardNamePlaceholder: 'Board name',
  slug: slug => `slug: ${slug}`,
  project: 'Project',
  noProject: 'No project (scratch sandboxes)',
  projectHintPre:
    'New tasks run in the project’s repo (a worktree per task); each task can still override its workspace at creation. Manage projects with ',
  projectHintCmd: 'hermes project',
  createBoard: 'Create board',
  orchestratorProfile: 'Orchestrator profile',
  defaultAssignee: 'Default assignee',
  defaultParen: '(default)',
  autoDecompose: 'Auto-decompose triage tasks',
  profileDescriptions: 'Profile descriptions',
  profileDescriptionsHint:
    'Descriptions guide the decomposer’s routing. Auto-generate with the auxiliary model, or write your own.',
  profileGoodAt: 'What is this profile good at?',
  auto: 'Auto',
  notify: {
    completedTitle: 'Task completed',
    blockedTitle: 'Task blocked — needs your input',
    blockLoopTitle: 'Task routed to triage — needs a decision',
    gaveUpTitle: 'Task stopped',
    gaveUpBody: 'Hermes couldn’t finish this task. Open Kanban to see why and reassign it.',
    crashedTitle: 'Task hit a problem — Hermes will retry it automatically',
    timedOutTitle: 'Task took too long — Hermes will retry it automatically',
    openKanban: 'Open Kanban',
    artifacts: (n: number) => `${n} artifacts`
  }
}

const ja: KanbanMessages = {
  nav: 'カンバン',
  openBoard: 'カンバン: ボードを開く',
  newTaskCommand: 'カンバン: 新しいタスク',
  countTip: (running, ready) => `カンバン — 実行中 ${running}、待機 ${ready}`,
  col: {
    triage: { label: 'トリアージ', help: '生のアイデア — スペシファイアが仕様に整えます。' },
    todo: { label: 'Todo', help: '依存関係の待ち、または未割り当て。' },
    scheduled: { label: 'スケジュール', help: '予定時刻を待っています。' },
    ready: { label: 'Ready', help: '依存関係が解決済み — プロフィールを割り当てるとディスパッチャが実行します。' },
    running: { label: '実行中', help: 'ワーカーが取得済み — エージェントが作業中。ディスパッチャが設定します。' },
    blocked: { label: 'ブロック', help: 'ワーカーが人間の入力を求めています。' },
    review: { label: 'レビュー', help: 'レビューエージェントが作業を確認中。ディスパッチャが設定します。' },
    done: { label: '完了', help: '完了。依存する子タスクが Ready になります。' },
    archived: { label: 'アーカイブ', help: 'デフォルトのボード表示から非表示。' }
  },
  locked: {
    review: 'レビューは、レビューエージェントがカードを取得するとディスパッチャによって設定されます。',
    running: '実行中は、ワーカーがカードを取得するとディスパッチャによって設定されます。',
    scheduled: 'スケジュールには起動時刻が必要です — エージェントが設定します。ドラッグでは移動できません。'
  },
  arcRunning: 'エージェントが現在作業中です。',
  arcStale: '取得済みですが、2分以上ワーカーのハートビートがありません — ディスパッチャが再取得します。',
  title: 'カンバン',
  orchestrationSettings: 'オーケストレーション設定',
  newTask: '新しいタスク',
  filterCards: 'カードを絞り込み…',
  noMatch: 'フィルタに一致するタスクはありません',
  noTasks: 'このボードにタスクはありません',
  open: '開く',
  select: modifier => `選択（${modifier}クリック）`,
  deselect: '選択解除',
  moveTo: label => `${label} へ移動`,
  delete: '削除',
  reviewChecking: 'レビューエージェントが完了した作業を確認中です。',
  attachedTip: name => `${name} が担当 — ディスパッチャが次のティック（≤1分）で引き渡します。`,
  orchestratorTip: name => `${name}（オーケストレーター）が次のティックでこれを取得し、仕様を書きます。`,
  autoAssignTip: name => `次のディスパッチティックで「${name}」（kanban.default_assignee）に自動割り当てされます。`,
  wontRun: '実行されません',
  wontRunTip:
    'Ready のカードはプロフィールが割り当てられて初めて実行されます。カードを開いて担当を設定するか、オーケストレーション設定でデフォルトの担当を設定してください。',
  noHeartbeat: 'ハートビートなし',
  expand: label => `${label} を展開`,
  collapse: label => `${label} を折りたたむ`,
  newTaskIn: label => `${label} に新しいタスク`,
  empty: '空',
  unassigned: '未割り当て',
  filters: 'フィルタ',
  allProfiles: 'すべてのプロフィール',
  allTenants: 'すべてのテナント',
  showArchived: 'アーカイブを表示',
  groupRunning: '実行中をプロフィールでグループ化',
  nSelected: n => `${n} 件選択中`,
  moveToShort: '移動',
  assign: '割り当て',
  unassignAction: '割り当て解除',
  archive: 'アーカイブ',
  clearSelection: '選択をクリア（Esc）',
  refused: '拒否されました',
  bulkFailed: (failed, total, err) => `${total} 件中 ${failed} 件が失敗 — ${err}。失敗したカードは選択されたままです。`,
  titlePlaceholderTriage: '大まかなアイデア — スペシファイアが具体化します',
  titlePlaceholder: 'タイトル',
  descPlaceholder: '説明（任意）',
  priority: '優先度',
  workspace: 'ワークスペース',
  boardDefaultSuffix: '・ボード既定',
  workspaceOverride: 'ワークスペースパス（任意の上書き）',
  model: 'モデル',
  modelInherit: 'プロファイル既定',
  modelClear: 'モデル指定を解除',
  modelHint: 'このタスクを特定のモデルと思考深度で実行します。未設定なら担当プロファイルの設定を使用します。',
  workspaceInherit: 'ボードのプロジェクトディレクトリを継承',
  workspaceInheritDir: dir => `空欄にすると ${dir} を継承します`,
  workspaceInheritGeneric: '空欄にするとボードのプロジェクトディレクトリを継承します。',
  assignee: '担当',
  defaultOption: name => `${name}（既定）`,
  parkedOption: '未割り当て（保留 — 実行されません）',
  skills: 'スキル（カンマ区切り）',
  skillsPlaceholder: 'translation, github',
  parent: '親（完了するまでブロック）',
  noParent: '— 親なし —',
  goalMode: 'ゴールモード（ジャッジが完了と認めるまでワーカーがループ）',
  creating: '作成中…',
  createTask: 'タスクを作成',
  cancel: 'キャンセル',
  save: '保存',
  estimate: '見積もり',
  estimateEffort: '工数を見積もり',
  estimating: '見積もり中…',
  reEstimate: '再見積もり',
  makesModelCall: 'モデル呼び出しあり',
  estimateTip: '補助モデルによるトークン数と複雑度の概算 — モデル呼び出しを行います。',
  estimateTipLong: '補助モデルを呼び出してトークン数と複雑度を概算します。目安であり、請求ではありません。',
  roughEstimate: '概算',
  tokUnit: 'tok',
  couldNotEstimate: '見積もりできませんでした',
  complexity: { S: '小', M: '中', L: '大' },
  introBody:
    'カードはあなたではなくエージェントが実行します。担当を設定したカードを Ready に置くと、1分以内にエージェントが取得します。担当がなければ実行されません。トリアージ: エージェントがまずアイデアを適切なタスクに書き直します。Todo: 他のカード待ち。スケジュール: タイマー待ち。実行中とレビュー: エージェントのレーンなので手を出さないでください。ブロック: あなたの対応待ちです。結果はカードに戻ってきます。',
  introGotIt: '了解',
  evtCreated: (where, assignee) => `作成${where ? `（${where}）` : ''}${assignee ? `・${assignee} に割り当て` : ''}`,
  evtMovedTo: col => `${col} へ移動`,
  evtCardReopened: card => `${card} が再オープン`,
  evtAssignedTo: assignee => `${assignee} に割り当て`,
  evtUnassigned: '割り当て解除',
  evtCommentBy: author => `${author} のコメント`,
  evtClaimedReview: 'レビューエージェントが取得',
  evtClaimedWorker: 'ワーカーが取得',
  evtWorkerStarted: 'ワーカー開始',
  evtCompleted: '完了',
  evtBlocked: 'ブロック — 人間の入力が必要',
  evtUnblocked: col => `ブロック解除${col ? ` → ${col}` : ' → Ready'}`,
  evtReclaimed: '再取得 — キューに戻しました',
  evtSpecified: 'トリアージエージェントが仕様を作成',
  evtPromoted: '依存関係が完了 — Ready に昇格',
  evtScheduled: '後で実行するようスケジュール',
  evtArchived: 'アーカイブ済み',
  evtReprioritized: priority => `優先度を ${priority} に設定`,
  evtClaimExtended: 'ワーカーは実行中 — 時間を延長',
  evtNotStartedYet: 'まだ開始できません',
  evtWorkspaceBusy: card => `まだ開始できません — ${card} がワークスペースを使用中`,
  evtProgress: '進捗',
  evtSessionOpened: 'ワーカーのセッションを開始',
  evtWorkerReady: 'ワーカーの準備完了',
  evtSessionEnded: 'ワーカーのセッションが終了',
  evtTemporaryWorkspace: '一時ワークスペース — タスク完了時に削除',
  evtUnfinished: 'ワーカーがカードを完了せずに停止',
  evtCrashed: 'ワーカーがクラッシュ',
  evtTimedOut: 'ワーカーが制限時間を超過',
  evtGaveUp: '再試行を停止 — 人間の入力が必要',
  evtWaits: '別のカードを待機中',
  evtWaitsOn: card => `${card} を待機中`,
  evtLinked: card => `${card} に依存`,
  evtUnlinked: card => `${card} への依存を解除`,
  evtRunsAgain: card => `${card} が再オープン — このカードは再実行が必要`,
  evtAttached: 'ファイルを添付',
  evtEdited: '詳細を編集',
  evtModelSet: model => `モデルを ${model} に設定`,
  evtModelCleared: 'モデルをプロファイルの既定に設定',
  evtEffortSet: effort => `思考深度を ${effort} に設定`,
  evtEffortCleared: '思考深度をプロファイルの既定に設定',
  evtReviewRequested: 'レビューに送信',
  evtChangesRequested: '変更をリクエスト',
  evtReviewReopened: 'レビューから差し戻し',
  evtBlockLoop: col => `再びブロック — ${col} へ移動`,
  evtReviewPaused: 'レビューを一時停止 — 依存先のカードが再オープン',
  evtExitCode: code => `終了コード ${code}`,
  evtSignal: signal => `シグナル ${signal} で強制終了`,
  evtTimeLimit: (ran, limit) => `${ran} 秒実行、上限 ${limit} 秒`,
  evtSplitFailed: '自動で計画できませんでした',
  evtNoProfile: name => `未開始 — プロファイル ${name} がありません`,
  someone: '誰か',
  metaPriority: '優先度',
  metaTenant: 'テナント',
  metaCreatedBy: '作成者',
  metaCreated: '作成',
  metaWorkerPid: 'ワーカー PID',
  blockKindTip: kind =>
    kind === 'needs_input'
      ? 'ワーカーが人間の入力を求めています。'
      : kind === 'capability'
        ? 'ワーカーが越えられない能力の壁に当たりました。'
        : kind === 'transient'
          ? 'ワーカーが一時的なエラーで失敗しました。'
          : 'ワーカーが待機すべき依存関係を報告しました。',
  blockReason: 'ブロック種別',
  blockRecurrences: 'ブロック回数',
  blockRecurrencesTip: '人間がブロック解除した後、同じ理由で再ブロックされた回数。',
  consecutiveFailures: '連続失敗',
  lastFailureError: '直近の失敗',
  unblockedMessage: id => `${id} をブロック解除しました。次のティックで実行できます。`,
  readyUnassignedTitle: 'Ready ですが未割り当て — このカードは実行されません。',
  readyUnassignedBody:
    'ディスパッチャは担当のある Ready カードのみ取得します。上の担当フィールドでプロフィールを選ぶ（またはオーケストレーション設定でデフォルトの担当を設定する）と、1分以内に実行されます。',
  diagnosticsN: n => `診断・${n}`,
  commandCopied: 'コマンドをコピーしました',
  description: '説明',
  editDescription: '説明を編集',
  cancelEdit: '編集をキャンセル',
  noDescription: 'まだ説明はありません。',
  result: '結果',
  latestSummary: '最新のサマリー',
  dependencies: '依存関係',
  blockedBy: 'ブロック元',
  blocks: 'ブロック先',
  comments: n => `コメント・${n}`,
  commentsHelpRunning:
    'このタスクは実行中です。あなたのメモは数秒以内にワーカーの現在のターンに取り込まれます — ブロック/解除の操作は不要です。「メモを付けて再キュー」を選ぶと、メモを文脈に含めてタスクを最初からやり直します。',
  commentsHelp:
    'コメントはタスクのスレッドに追加されます。ワーカーがタスクを取得すると、文脈の一部として読み込みます。',
  send: '送信',
  comment: 'コメント',
  messageWorker: '実行中のワーカーにメッセージ…',
  addComment: 'コメントを追加…',
  deliveredLive: '数秒以内に実行中のワーカーへ届きます。',
  requeueWithNote: 'メモを付けて再キュー',
  notePosted: 'メモを投稿しました — ワーカーを再キューしました',
  activity: n => `アクティビティ・${n}`,
  runs: n => `実行・${n}`,
  progress: n => `進捗・${n}`,
  progressHelp: '直近の実行の最新100件のメッセージから結果を分ごとにまとめ、現地時間で新しい順に表示します。',
  recentResults: '最近の結果',
  showAllResults: 'すべて表示',
  minuteFiles: {
    failed: 'エラー箇所',
    changed: '変更',
    created: '作成',
    deleted: '削除',
    read: '読み取り',
    matches: '一致したファイル'
  },
  minute: {
    openParents: n => `確認したカードの未完了の依存先 ${n} 件`,
    blocked: () => 'カードがブロックされました',
    cardDone: () => 'カード完了',
    commented: n => `コメントを ${n} 件投稿`,
    subtasksDone: n => `サブタスク ${n} 件完了`,
    subtasksFailed: n => `サブタスク ${n} 件失敗`,
    committed: n => `${n} 件コミット`,
    diffFiles: n => `差分 ${n} ファイル`,
    consoleErrors: (n, w) => (n || w ? `コンソール · エラー ${n} 件、警告 ${w} 件` : 'コンソールにエラー、警告なし'),
    elements: n => `一致した要素 ${n} 件`,
    screenshots: n => `スクリーンショット ${n} 枚`,
    sources: n => `ウェブ検索結果 ${n} 件`,
    lintFailed: () => 'Lint エラー',
    failed: n => `テスト ${n} 件失敗`,
    buildFailed: () => 'ビルド失敗',
    errors: n => `エラー ${n} 件`,
    passed: n => `テスト ${n} 件成功`,
    built: () => 'ビルド成功',
    changed: n => `${n} 件編集`,
    completed: (n, total) => `${total} ステップ中 ${n} 件完了`,
    delegated: n => `${n} 件委任`,
    inspected: n => `画面確認 ${n} 回`,
    matches: n => `${n} 件一致`,
    read: n => `${n} ファイル読み取り`,
    researched: n => `${n} ページ参照`,
    searched: n => `${n} 回検索`,
    reviewed: () => '関連情報を確認'
  },
  workerLog: 'ワーカーログ',
  workerLogTail: 'ワーカーログ・末尾',
  attachments: n => `添付・${n}`,
  noAttachments: 'まだ添付はありません。',
  uploadAttachment: '添付をアップロード',
  taskActions: 'タスクの操作',
  copyTaskId: 'タスク ID をコピー',
  copyTitle: 'タイトルをコピー',
  copiedId: id => `${id} をコピーしました`,
  copiedTitle: 'タイトルをコピーしました',
  close: '閉じる',
  working: '作業中',
  board: 'ボード',
  newBoard: '新しいボード',
  switchBoard: 'ボードを切り替え',
  pinBoard: 'ボードを固定',
  unpinBoard: 'ボードの固定を解除',
  pinnedBoards: '固定したボード',
  pinnedBoardsHint: 'ドラッグ、または Alt + 左右キーで並べ替え',
  newBoardDots: '新しいボード…',
  exportDots: 'エクスポート…',
  importDots: 'インポート…',
  renameDots: '名前を変更…',
  settingsDots: '設定…',
  exportBoardTitle: 'ボードをエクスポート…',
  importBoardTitle: 'ボードをインポート…',
  boardExported: path => `ボードを ${path} にエクスポートしました`,
  boardImported: name => `${name} をインポートしました`,
  boardImportedAs: slug => `その名前は使用中のため ${slug} としてインポートしました`,
  renameBoardTitle: 'ボード名を変更',
  deleteBoardTitle: name => `「${name}」を削除しますか？`,
  deleteBoardConfirm: 'ボードは消去されずアーカイブされます。タスクと添付ファイルはディスクに残り、復元できます。',
  boardArchived: path => `ボードを ${path} にアーカイブしました`,
  boardSettingsFor: name => `ボード設定 — ${name}`,
  projectOwnerMissing: agent =>
    `このボードのプロジェクトはエージェント「${agent}」のものでしたが、そのエージェントにはもうありません。ここでプロジェクトを選び直すまで新しいタスクは作成できません。`,
  name: '名前',
  boardNamePlaceholder: 'ボード名',
  slug: slug => `slug: ${slug}`,
  project: 'プロジェクト',
  noProject: 'プロジェクトなし（スクラッチのサンドボックス）',
  projectHintPre:
    '新しいタスクはプロジェクトのリポジトリで実行されます（タスクごとに worktree）。各タスクは作成時にワークスペースを上書きできます。プロジェクトの管理は ',
  projectHintCmd: 'hermes project',
  createBoard: 'ボードを作成',
  orchestratorProfile: 'オーケストレータープロフィール',
  defaultAssignee: 'デフォルトの担当',
  defaultParen: '（既定）',
  autoDecompose: 'トリアージタスクを自動分解',
  profileDescriptions: 'プロフィールの説明',
  profileDescriptionsHint:
    '説明はデコンポーザーのルーティングを導きます。補助モデルで自動生成するか、自分で書いてください。',
  profileGoodAt: 'このプロフィールの得意分野は？',
  auto: '自動',
  notify: {
    completedTitle: 'タスク完了',
    blockedTitle: 'タスクがブロック中 — 入力が必要です',
    blockLoopTitle: 'タスクをトリアージへ移動 — 判断が必要です',
    gaveUpTitle: 'タスクが停止しました',
    gaveUpBody: 'Hermes はこのタスクを完了できませんでした。かんばんを開いて原因を確認し、再割り当てしてください。',
    crashedTitle: 'タスクで問題が発生 — Hermes が自動で再試行します',
    timedOutTitle: 'タスクに時間がかかりすぎました — Hermes が自動で再試行します',
    openKanban: 'かんばんを開く',
    artifacts: (n: number) => `成果物 ${n} 件`
  }
}

const zh: KanbanMessages = {
  nav: '看板',
  openBoard: '看板：打开面板',
  newTaskCommand: '看板：新建任务',
  countTip: (running, ready) => `看板 — 运行中 ${running}、就绪 ${ready}`,
  col: {
    triage: { label: '分诊', help: '原始想法 — 由细化代理整理出规格。' },
    todo: { label: '待办', help: '等待依赖，或未分配。' },
    scheduled: { label: '已排期', help: '等待预定时间到来。' },
    ready: { label: '就绪', help: '依赖已满足 — 分配一个配置档，调度器即会运行它。' },
    running: { label: '运行中', help: '已被工作单元领取 — 有代理在处理。由调度器设置。' },
    blocked: { label: '受阻', help: '工作单元需要人工输入。' },
    review: { label: '审查', help: '审查代理正在检查工作。由调度器设置。' },
    done: { label: '完成', help: '已完成；依赖它的子任务变为就绪。' },
    archived: { label: '已归档', help: '从默认面板视图中隐藏。' }
  },
  locked: {
    review: '审查状态由调度器在审查代理领取卡片时设置。',
    running: '运行中由调度器在工作单元领取卡片时设置。',
    scheduled: '排期需要唤醒时间 — 由代理设置；无法拖入。'
  },
  arcRunning: '有代理正在处理它。',
  arcStale: '已领取，但超过 2 分钟没有工作单元心跳 — 调度器将重新领取。',
  title: '看板',
  orchestrationSettings: '编排设置',
  newTask: '新建任务',
  filterCards: '筛选卡片…',
  noMatch: '没有符合筛选条件的任务',
  noTasks: '此面板暂无任务',
  open: '打开',
  select: modifier => `选择（${modifier}点击）`,
  deselect: '取消选择',
  moveTo: label => `移动到 ${label}`,
  delete: '删除',
  reviewChecking: '审查代理正在检查已完成的工作。',
  attachedTip: name => `${name} 已接手 — 调度器将在下一个周期（≤1 分钟）移交。`,
  orchestratorTip: name => `${name}（编排者）将在下一个周期领取并撰写规格。`,
  autoAssignTip: name => `将在下一个调度周期自动分配给“${name}”（kanban.default_assignee）。`,
  wontRun: '不会运行',
  wontRunTip: '就绪卡片只有在分配了配置档后才会运行。打开卡片设置负责人，或在编排设置中配置默认负责人。',
  noHeartbeat: '无心跳',
  expand: label => `展开 ${label}`,
  collapse: label => `折叠 ${label}`,
  newTaskIn: label => `在 ${label} 新建任务`,
  empty: '空',
  unassigned: '未分配',
  filters: '筛选',
  allProfiles: '所有配置档',
  allTenants: '所有租户',
  showArchived: '显示已归档',
  groupRunning: '按配置档分组运行中',
  nSelected: n => `已选择 ${n} 个`,
  moveToShort: '移动到',
  assign: '分配',
  unassignAction: '取消分配',
  archive: '归档',
  clearSelection: '清除选择（Esc）',
  refused: '被拒绝',
  bulkFailed: (failed, total, err) => `${total} 个中有 ${failed} 个失败 — ${err}。失败的卡片仍保持选中。`,
  titlePlaceholderTriage: '大致想法 — 细化代理会补全',
  titlePlaceholder: '标题',
  descPlaceholder: '描述（可选）',
  priority: '优先级',
  workspace: '工作区',
  boardDefaultSuffix: '・面板默认',
  workspaceOverride: '工作区路径（可选覆盖）',
  model: '模型',
  modelInherit: '配置文件默认',
  modelClear: '清除模型覆盖',
  modelHint: '让该任务使用指定的模型与思考深度。未设置时使用所指派配置文件自身的设置。',
  workspaceInherit: '继承面板的项目目录',
  workspaceInheritDir: dir => `留空则继承 ${dir}`,
  workspaceInheritGeneric: '留空则继承面板的项目目录。',
  assignee: '负责人',
  defaultOption: name => `${name}（默认）`,
  parkedOption: '未分配（搁置 — 不会运行）',
  skills: '技能（逗号分隔）',
  skillsPlaceholder: 'translation, github',
  parent: '父任务（完成前会阻塞）',
  noParent: '— 无父任务 —',
  goalMode: '目标模式（工作单元循环直到评判代理认可完成）',
  creating: '创建中…',
  createTask: '创建任务',
  cancel: '取消',
  save: '保存',
  estimate: '估算',
  estimateEffort: '估算工作量',
  estimating: '估算中…',
  reEstimate: '重新估算',
  makesModelCall: '会调用模型',
  estimateTip: '由辅助模型对令牌数和复杂度的粗略估算 — 会调用模型。',
  estimateTipLong: '快速调用辅助模型来估算令牌数和复杂度。仅供参考，并非账单。',
  roughEstimate: '粗略估算',
  tokUnit: 'tok',
  couldNotEstimate: '无法估算',
  complexity: { S: '小', M: '中', L: '大' },
  introBody:
    '卡片不由你运行，而是由代理运行。把带有负责人的卡片放入“就绪”，代理会在一分钟内领取。没有负责人就不会运行。分诊：代理先把想法改写成合适的任务。待办：等待其他卡片。已排期：等待计时器。运行中与审查：这是代理的通道，请勿插手。受阻：正在等你。结果会回到卡片上。',
  introGotIt: '知道了',
  evtCreated: (where, assignee) => `已创建${where ? `（${where}）` : ''}${assignee ? `・分配给 ${assignee}` : ''}`,
  evtMovedTo: col => `移动到 ${col}`,
  evtCardReopened: card => `${card} 已重新打开`,
  evtAssignedTo: assignee => `分配给 ${assignee}`,
  evtUnassigned: '取消分配',
  evtCommentBy: author => `${author} 的评论`,
  evtClaimedReview: '被审查代理领取',
  evtClaimedWorker: '被工作单元领取',
  evtWorkerStarted: '工作单元已启动',
  evtCompleted: '已完成',
  evtBlocked: '受阻 — 需要人工输入',
  evtUnblocked: col => `已解除阻塞${col ? ` → ${col}` : ' → 就绪'}`,
  evtReclaimed: '已重新领取 — 已放回队列',
  evtSpecified: '分诊代理已撰写规格',
  evtPromoted: '依赖已完成 — 提升为就绪',
  evtScheduled: '已排期稍后运行',
  evtArchived: '已归档',
  evtReprioritized: priority => `优先级设为 ${priority}`,
  evtClaimExtended: '工作单元仍在运行 — 已延长时间',
  evtNotStartedYet: '暂时无法启动',
  evtWorkspaceBusy: card => `暂时无法启动 — ${card} 正在使用工作区`,
  evtProgress: '进展',
  evtSessionOpened: '工作单元会话已打开',
  evtWorkerReady: '工作单元已就绪',
  evtSessionEnded: '工作单元会话已结束',
  evtTemporaryWorkspace: '临时工作区 — 任务完成后删除',
  evtUnfinished: '工作单元未完成卡片便已停止',
  evtCrashed: '工作单元已崩溃',
  evtTimedOut: '工作单元已超时',
  evtGaveUp: '已停止重试 — 需要人工输入',
  evtWaits: '正在等待另一张卡片',
  evtWaitsOn: card => `正在等待 ${card}`,
  evtLinked: card => `现在依赖 ${card}`,
  evtUnlinked: card => `不再依赖 ${card}`,
  evtRunsAgain: card => `${card} 已重新打开 — 此卡片需要重新运行`,
  evtAttached: '已添加附件',
  evtEdited: '详情已编辑',
  evtModelSet: model => `模型设为 ${model}`,
  evtModelCleared: '模型设为配置文件默认值',
  evtEffortSet: effort => `思考深度设为 ${effort}`,
  evtEffortCleared: '思考深度设为配置文件默认值',
  evtReviewRequested: '已提交审查',
  evtChangesRequested: '已要求修改',
  evtReviewReopened: '已从审查退回',
  evtBlockLoop: col => `再次受阻 — 已移动到 ${col}`,
  evtReviewPaused: '审查已暂停 — 所依赖的卡片已重新打开',
  evtExitCode: code => `退出代码 ${code}`,
  evtSignal: signal => `被信号 ${signal} 终止`,
  evtTimeLimit: (ran, limit) => `已运行 ${ran} 秒，上限 ${limit} 秒`,
  evtSplitFailed: '无法自动规划',
  evtNoProfile: name => `未启动 — 没有名为 ${name} 的配置文件`,
  someone: '某人',
  metaPriority: '优先级',
  metaTenant: '租户',
  metaCreatedBy: '创建者',
  metaCreated: '创建于',
  metaWorkerPid: '工作单元 PID',
  blockKindTip: kind =>
    kind === 'needs_input'
      ? '工作单元正在等待人工输入。'
      : kind === 'capability'
        ? '工作单元遇到了无法逾越的能力限制。'
        : kind === 'transient'
          ? '工作单元因临时性错误失败。'
          : '工作单元报告了需要等待的依赖。',
  blockReason: '阻塞类型',
  blockRecurrences: '阻塞次数',
  blockRecurrencesTip: '人工解除阻塞后，该任务因同一原因再次阻塞的次数。',
  consecutiveFailures: '连续失败',
  lastFailureError: '最近失败',
  unblockedMessage: id => `已解除 ${id} 的阻塞。任务将在下一轮调度中就绪。`,
  readyUnassignedTitle: '就绪但未分配 — 这张卡片永远不会运行。',
  readyUnassignedBody:
    '调度器只领取有负责人的就绪卡片。在上面的负责人字段选择一个配置档（或在编排设置中设置默认负责人），它会在一分钟内运行。',
  diagnosticsN: n => `诊断・${n}`,
  commandCopied: '命令已复制',
  description: '描述',
  editDescription: '编辑描述',
  cancelEdit: '取消编辑',
  noDescription: '暂无描述。',
  result: '结果',
  latestSummary: '最新摘要',
  dependencies: '依赖关系',
  blockedBy: '受阻于',
  blocks: '阻塞',
  comments: n => `评论・${n}`,
  commentsHelpRunning:
    '此任务正在运行。你的备注会在几秒内融入工作单元当前的回合 — 无需阻塞/解除操作。选择“附带备注重新入队”则会带着你的备注从头重跑任务。',
  commentsHelp: '评论会添加到任务讨论串。工作单元领取任务时会将其作为上下文的一部分读取。',
  send: '发送',
  comment: '评论',
  messageWorker: '给运行中的工作单元发消息…',
  addComment: '添加评论…',
  deliveredLive: '几秒内送达运行中的工作单元。',
  requeueWithNote: '附带备注重新入队',
  notePosted: '备注已发布 — 工作单元已重新入队',
  activity: n => `活动・${n}`,
  runs: n => `运行・${n}`,
  progress: n => `进度・${n}`,
  progressHelp: '最近一次运行最新 100 条消息中的结果按分钟汇总，按本地时间从新到旧排列。',
  recentResults: '最近的结果',
  showAllResults: '查看全部',
  minuteFiles: {
    failed: '出错文件',
    changed: '已修改',
    created: '已创建',
    deleted: '已删除',
    read: '已读取',
    matches: '匹配文件'
  },
  minute: {
    openParents: n => `已查看的卡片有 ${n} 个未完成的依赖项`,
    blocked: () => '卡片已阻塞',
    cardDone: () => '卡片已完成',
    commented: n => `已发布 ${n} 条评论`,
    subtasksDone: n => `已完成 ${n} 项子任务`,
    subtasksFailed: n => `${n} 项子任务失败`,
    committed: n => `已创建 ${n} 次提交`,
    diffFiles: n => `${n} 个文件有差异`,
    consoleErrors: (n, w) => (n || w ? `控制台 · ${n} 个错误，${w} 个警告` : '控制台无错误或警告'),
    elements: n => `${n} 个匹配元素`,
    screenshots: n => `已截取 ${n} 张屏幕截图`,
    sources: n => `${n} 条网页搜索结果`,
    lintFailed: () => '代码检查失败',
    failed: n => `${n} 项测试失败`,
    buildFailed: () => '构建失败',
    errors: n => `${n} 个错误`,
    passed: n => `${n} 项测试通过`,
    built: () => '构建成功',
    changed: n => `已修改 ${n} 处`,
    completed: (n, total) => `已完成 ${n}/${total} 步`,
    delegated: n => `已委派 ${n} 项任务`,
    inspected: n => `${n} 次视觉检查`,
    matches: n => `找到 ${n} 个匹配项`,
    read: n => `已读取 ${n} 个文件`,
    researched: n => `已查阅 ${n} 个页面`,
    searched: n => `搜索 ${n} 次`,
    reviewed: () => '已查看相关信息'
  },
  workerLog: '工作单元日志',
  workerLogTail: '工作单元日志・末尾',
  attachments: n => `附件・${n}`,
  noAttachments: '暂无附件。',
  uploadAttachment: '上传附件',
  taskActions: '任务操作',
  copyTaskId: '复制任务 ID',
  copyTitle: '复制标题',
  copiedId: id => `已复制 ${id}`,
  copiedTitle: '已复制标题',
  close: '关闭',
  working: '进行中',
  board: '面板',
  newBoard: '新建面板',
  switchBoard: '切换面板',
  pinBoard: '固定面板',
  unpinBoard: '取消固定面板',
  pinnedBoards: '已固定面板',
  pinnedBoardsHint: '拖动或按 Alt + 左/右方向键重新排序',
  newBoardDots: '新建面板…',
  exportDots: '导出…',
  importDots: '导入…',
  renameDots: '重命名…',
  settingsDots: '设置…',
  exportBoardTitle: '导出面板…',
  importBoardTitle: '导入面板…',
  boardExported: path => `面板已导出至 ${path}`,
  boardImported: name => `已导入 ${name}`,
  boardImportedAs: slug => `该名称已被占用，已导入为 ${slug}`,
  renameBoardTitle: '重命名面板',
  deleteBoardTitle: name => `确定删除“${name}”？`,
  deleteBoardConfirm: '面板会被归档而非清除，其任务和附件仍保留在磁盘上，可以恢复。',
  boardArchived: path => `面板已归档至 ${path}`,
  boardSettingsFor: name => `面板设置 — ${name}`,
  projectOwnerMissing: agent =>
    `此面板的项目属于智能体“${agent}”，但该智能体已不再拥有它。在此重新选择项目之前，无法新建任务。`,
  name: '名称',
  boardNamePlaceholder: '面板名称',
  slug: slug => `slug: ${slug}`,
  project: '项目',
  noProject: '无项目（临时沙箱）',
  projectHintPre:
    '新任务将在项目的仓库中运行（每个任务一个 worktree）；每个任务在创建时仍可覆盖其工作区。管理项目请使用 ',
  projectHintCmd: 'hermes project',
  createBoard: '创建面板',
  orchestratorProfile: '编排者配置档',
  defaultAssignee: '默认负责人',
  defaultParen: '（默认）',
  autoDecompose: '自动分解分诊任务',
  profileDescriptions: '配置档说明',
  profileDescriptionsHint: '说明用于引导分解器的路由。可用辅助模型自动生成，或自行填写。',
  profileGoodAt: '这个配置档擅长什么？',
  auto: '自动',
  notify: {
    completedTitle: '任务已完成',
    blockedTitle: '任务受阻 — 需要你的输入',
    blockLoopTitle: '任务已转入分类 — 需要人工决定',
    gaveUpTitle: '任务已停止',
    gaveUpBody: 'Hermes 无法完成这个任务。打开看板查看原因并重新分配。',
    crashedTitle: '任务遇到问题 — Hermes 将自动重试',
    timedOutTitle: '任务耗时过长 — Hermes 将自动重试',
    openKanban: '打开看板',
    artifacts: (n: number) => `${n} 个产物`
  }
}

const zhHant: KanbanMessages = {
  nav: '看板',
  openBoard: '看板：開啟面板',
  newTaskCommand: '看板：新增任務',
  countTip: (running, ready) => `看板 — 執行中 ${running}、就緒 ${ready}`,
  col: {
    triage: { label: '分類', help: '原始想法 — 由細化代理整理出規格。' },
    todo: { label: '待辦', help: '等待相依項目，或未指派。' },
    scheduled: { label: '已排程', help: '等待預定時間到來。' },
    ready: { label: '就緒', help: '相依項目已滿足 — 指派一個設定檔，排程器便會執行它。' },
    running: { label: '執行中', help: '已被工作單元領取 — 有代理在處理。由排程器設定。' },
    blocked: { label: '受阻', help: '工作單元需要人工輸入。' },
    review: { label: '審查', help: '審查代理正在檢查工作。由排程器設定。' },
    done: { label: '完成', help: '已完成；相依它的子任務變為就緒。' },
    archived: { label: '已封存', help: '從預設面板檢視中隱藏。' }
  },
  locked: {
    review: '審查狀態由排程器在審查代理領取卡片時設定。',
    running: '執行中由排程器在工作單元領取卡片時設定。',
    scheduled: '排程需要喚醒時間 — 由代理設定；無法拖入。'
  },
  arcRunning: '有代理正在處理它。',
  arcStale: '已領取，但超過 2 分鐘沒有工作單元心跳 — 排程器將重新領取。',
  title: '看板',
  orchestrationSettings: '編排設定',
  newTask: '新增任務',
  filterCards: '篩選卡片…',
  noMatch: '沒有符合篩選條件的任務',
  noTasks: '此面板尚無任務',
  open: '開啟',
  select: modifier => `選取（${modifier}點擊）`,
  deselect: '取消選取',
  moveTo: label => `移至 ${label}`,
  delete: '刪除',
  reviewChecking: '審查代理正在檢查已完成的工作。',
  attachedTip: name => `${name} 已接手 — 排程器將在下一個週期（≤1 分鐘）移交。`,
  orchestratorTip: name => `${name}（編排者）將在下一個週期領取並撰寫規格。`,
  autoAssignTip: name => `將在下一個排程週期自動指派給「${name}」（kanban.default_assignee）。`,
  wontRun: '不會執行',
  wontRunTip: '就緒卡片只有在指派了設定檔後才會執行。開啟卡片設定負責人，或在編排設定中設定預設負責人。',
  noHeartbeat: '無心跳',
  expand: label => `展開 ${label}`,
  collapse: label => `摺疊 ${label}`,
  newTaskIn: label => `在 ${label} 新增任務`,
  empty: '空',
  unassigned: '未指派',
  filters: '篩選',
  allProfiles: '所有設定檔',
  allTenants: '所有租戶',
  showArchived: '顯示已封存',
  groupRunning: '依設定檔分組執行中',
  nSelected: n => `已選取 ${n} 個`,
  moveToShort: '移至',
  assign: '指派',
  unassignAction: '取消指派',
  archive: '封存',
  clearSelection: '清除選取（Esc）',
  refused: '被拒絕',
  bulkFailed: (failed, total, err) => `${total} 個中有 ${failed} 個失敗 — ${err}。失敗的卡片仍保持選取。`,
  titlePlaceholderTriage: '大致想法 — 細化代理會補全',
  titlePlaceholder: '標題',
  descPlaceholder: '描述（選填）',
  priority: '優先順序',
  workspace: '工作區',
  boardDefaultSuffix: '・面板預設',
  workspaceOverride: '工作區路徑（選填覆寫）',
  model: '模型',
  modelInherit: '設定檔預設',
  modelClear: '清除模型覆寫',
  modelHint: '讓此任務使用指定的模型與思考深度。未設定時使用所指派設定檔本身的設定。',
  workspaceInherit: '繼承面板的專案目錄',
  workspaceInheritDir: dir => `留空則繼承 ${dir}`,
  workspaceInheritGeneric: '留空則繼承面板的專案目錄。',
  assignee: '負責人',
  defaultOption: name => `${name}（預設）`,
  parkedOption: '未指派（擱置 — 不會執行）',
  skills: '技能（以逗號分隔）',
  skillsPlaceholder: 'translation, github',
  parent: '父任務（完成前會阻擋）',
  noParent: '— 無父任務 —',
  goalMode: '目標模式（工作單元循環直到評判代理認可完成）',
  creating: '建立中…',
  createTask: '建立任務',
  cancel: '取消',
  save: '儲存',
  estimate: '估算',
  estimateEffort: '估算工作量',
  estimating: '估算中…',
  reEstimate: '重新估算',
  makesModelCall: '會呼叫模型',
  estimateTip: '由輔助模型對 token 數與複雜度的粗略估算 — 會呼叫模型。',
  estimateTipLong: '快速呼叫輔助模型來估算 token 數與複雜度。僅供參考，並非帳單。',
  roughEstimate: '粗略估算',
  tokUnit: 'tok',
  couldNotEstimate: '無法估算',
  complexity: { S: '小', M: '中', L: '大' },
  introBody:
    '卡片不由你執行，而是由代理執行。把有負責人的卡片放入「就緒」，代理會在一分鐘內領取。沒有負責人就不會執行。分類：代理先把想法改寫成合適的任務。待辦：等待其他卡片。已排程：等待計時器。執行中與審查：這是代理的通道，請勿插手。受阻：正在等你。結果會回到卡片上。',
  introGotIt: '知道了',
  evtCreated: (where, assignee) => `已建立${where ? `（${where}）` : ''}${assignee ? `・指派給 ${assignee}` : ''}`,
  evtMovedTo: col => `移至 ${col}`,
  evtCardReopened: card => `${card} 已重新開啟`,
  evtAssignedTo: assignee => `指派給 ${assignee}`,
  evtUnassigned: '取消指派',
  evtCommentBy: author => `${author} 的留言`,
  evtClaimedReview: '被審查代理領取',
  evtClaimedWorker: '被工作單元領取',
  evtWorkerStarted: '工作單元已啟動',
  evtCompleted: '已完成',
  evtBlocked: '受阻 — 需要人工輸入',
  evtUnblocked: col => `已解除阻擋${col ? ` → ${col}` : ' → 就緒'}`,
  evtReclaimed: '已重新領取 — 已放回佇列',
  evtSpecified: '分類代理已撰寫規格',
  evtPromoted: '相依項目已完成 — 提升為就緒',
  evtScheduled: '已排程稍後執行',
  evtArchived: '已封存',
  evtReprioritized: priority => `優先順序設為 ${priority}`,
  evtClaimExtended: '工作單元仍在執行 — 已延長時間',
  evtNotStartedYet: '暫時無法啟動',
  evtWorkspaceBusy: card => `暫時無法啟動 — ${card} 正在使用工作區`,
  evtProgress: '進展',
  evtSessionOpened: '工作單元工作階段已開啟',
  evtWorkerReady: '工作單元已就緒',
  evtSessionEnded: '工作單元工作階段已結束',
  evtTemporaryWorkspace: '暫存工作區 — 任務完成後刪除',
  evtUnfinished: '工作單元未完成卡片便已停止',
  evtCrashed: '工作單元已當機',
  evtTimedOut: '工作單元已逾時',
  evtGaveUp: '已停止重試 — 需要人工輸入',
  evtWaits: '正在等待另一張卡片',
  evtWaitsOn: card => `正在等待 ${card}`,
  evtLinked: card => `現在相依於 ${card}`,
  evtUnlinked: card => `不再相依於 ${card}`,
  evtRunsAgain: card => `${card} 已重新開啟 — 此卡片需要重新執行`,
  evtAttached: '已新增附件',
  evtEdited: '詳細資料已編輯',
  evtModelSet: model => `模型設為 ${model}`,
  evtModelCleared: '模型設為設定檔預設值',
  evtEffortSet: effort => `思考深度設為 ${effort}`,
  evtEffortCleared: '思考深度設為設定檔預設值',
  evtReviewRequested: '已提交審查',
  evtChangesRequested: '已要求修改',
  evtReviewReopened: '已從審查退回',
  evtBlockLoop: col => `再次受阻 — 已移至 ${col}`,
  evtReviewPaused: '審查已暫停 — 所相依的卡片已重新開啟',
  evtExitCode: code => `結束代碼 ${code}`,
  evtSignal: signal => `被訊號 ${signal} 終止`,
  evtTimeLimit: (ran, limit) => `已執行 ${ran} 秒，上限 ${limit} 秒`,
  evtSplitFailed: '無法自動規劃',
  evtNoProfile: name => `未啟動 — 沒有名為 ${name} 的設定檔`,
  someone: '某人',
  metaPriority: '優先順序',
  metaTenant: '租戶',
  metaCreatedBy: '建立者',
  metaCreated: '建立於',
  metaWorkerPid: '工作單元 PID',
  blockKindTip: kind =>
    kind === 'needs_input'
      ? '工作單元正在等待人工輸入。'
      : kind === 'capability'
        ? '工作單元遇到了無法跨越的能力限制。'
        : kind === 'transient'
          ? '工作單元因暫時性錯誤失敗。'
          : '工作單元回報了需要等待的相依關係。',
  blockReason: '封鎖類型',
  blockRecurrences: '封鎖次數',
  blockRecurrencesTip: '人工解除封鎖後，該任務因同一原因再次封鎖的次數。',
  consecutiveFailures: '連續失敗',
  lastFailureError: '最近失敗',
  unblockedMessage: id => `已解除 ${id} 的封鎖。任務將在下一輪排程中就緒。`,
  readyUnassignedTitle: '就緒但未指派 — 這張卡片永遠不會執行。',
  readyUnassignedBody:
    '排程器只領取有負責人的就緒卡片。在上方的負責人欄位選擇一個設定檔（或在編排設定中設定預設負責人），它會在一分鐘內執行。',
  diagnosticsN: n => `診斷・${n}`,
  commandCopied: '指令已複製',
  description: '描述',
  editDescription: '編輯描述',
  cancelEdit: '取消編輯',
  noDescription: '尚無描述。',
  result: '結果',
  latestSummary: '最新摘要',
  dependencies: '相依關係',
  blockedBy: '受阻於',
  blocks: '阻擋',
  comments: n => `留言・${n}`,
  commentsHelpRunning:
    '此任務正在執行。你的備註會在幾秒內融入工作單元目前的回合 — 無需阻擋/解除操作。選擇「附上備註重新排入佇列」則會帶著你的備註從頭重跑任務。',
  commentsHelp: '留言會加入任務討論串。工作單元領取任務時會將其作為脈絡的一部分讀取。',
  send: '傳送',
  comment: '留言',
  messageWorker: '傳訊給執行中的工作單元…',
  addComment: '新增留言…',
  deliveredLive: '幾秒內送達執行中的工作單元。',
  requeueWithNote: '附上備註重新排入佇列',
  notePosted: '備註已發布 — 工作單元已重新排入佇列',
  activity: n => `活動・${n}`,
  runs: n => `執行・${n}`,
  progress: n => `進度・${n}`,
  progressHelp: '最近一次執行最新 100 則訊息中的結果按分鐘彙整，依當地時間由新到舊排列。',
  recentResults: '最近的結果',
  showAllResults: '查看全部',
  minuteFiles: {
    failed: '出錯檔案',
    changed: '已修改',
    created: '已建立',
    deleted: '已刪除',
    read: '已讀取',
    matches: '符合的檔案'
  },
  minute: {
    openParents: n => `已檢視的卡片有 ${n} 個未完成的相依項目`,
    blocked: () => '卡片已受阻',
    cardDone: () => '卡片已完成',
    commented: n => `已發佈 ${n} 則留言`,
    subtasksDone: n => `已完成 ${n} 項子任務`,
    subtasksFailed: n => `${n} 項子任務失敗`,
    committed: n => `已建立 ${n} 次提交`,
    diffFiles: n => `${n} 個檔案有差異`,
    consoleErrors: (n, w) => (n || w ? `主控台 · ${n} 個錯誤，${w} 個警告` : '主控台無錯誤或警告'),
    elements: n => `${n} 個相符元素`,
    screenshots: n => `已擷取 ${n} 張螢幕截圖`,
    sources: n => `${n} 則網頁搜尋結果`,
    lintFailed: () => '程式碼檢查失敗',
    failed: n => `${n} 項測試失敗`,
    buildFailed: () => '建置失敗',
    errors: n => `${n} 個錯誤`,
    passed: n => `${n} 項測試通過`,
    built: () => '建置成功',
    changed: n => `已修改 ${n} 處`,
    completed: (n, total) => `已完成 ${n}/${total} 步`,
    delegated: n => `已委派 ${n} 項任務`,
    inspected: n => `${n} 次視覺檢查`,
    matches: n => `找到 ${n} 個符合項目`,
    read: n => `已讀取 ${n} 個檔案`,
    researched: n => `已查閱 ${n} 個頁面`,
    searched: n => `搜尋 ${n} 次`,
    reviewed: () => '已查看相關資訊'
  },
  workerLog: '工作單元日誌',
  workerLogTail: '工作單元日誌・末尾',
  attachments: n => `附件・${n}`,
  noAttachments: '尚無附件。',
  uploadAttachment: '上傳附件',
  taskActions: '任務操作',
  copyTaskId: '複製任務 ID',
  copyTitle: '複製標題',
  copiedId: id => `已複製 ${id}`,
  copiedTitle: '已複製標題',
  close: '關閉',
  working: '進行中',
  board: '面板',
  newBoard: '新增面板',
  switchBoard: '切換面板',
  pinBoard: '釘選面板',
  unpinBoard: '取消釘選面板',
  pinnedBoards: '已釘選面板',
  pinnedBoardsHint: '拖曳或按 Alt + 左/右方向鍵重新排序',
  newBoardDots: '新增面板…',
  exportDots: '匯出…',
  importDots: '匯入…',
  renameDots: '重新命名…',
  settingsDots: '設定…',
  exportBoardTitle: '匯出面板…',
  importBoardTitle: '匯入面板…',
  boardExported: path => `面板已匯出至 ${path}`,
  boardImported: name => `已匯入 ${name}`,
  boardImportedAs: slug => `該名稱已被使用，已匯入為 ${slug}`,
  renameBoardTitle: '重新命名面板',
  deleteBoardTitle: name => `確定刪除「${name}」？`,
  deleteBoardConfirm: '面板會被封存而非清除，其任務和附件仍保留在磁碟上，可以還原。',
  boardArchived: path => `面板已封存至 ${path}`,
  boardSettingsFor: name => `面板設定 — ${name}`,
  projectOwnerMissing: agent =>
    `此面板的專案屬於代理「${agent}」，但該代理已不再擁有它。在此重新選擇專案之前，無法新增任務。`,
  name: '名稱',
  boardNamePlaceholder: '面板名稱',
  slug: slug => `slug: ${slug}`,
  project: '專案',
  noProject: '無專案（暫存沙箱）',
  projectHintPre:
    '新任務將在專案的儲存庫中執行（每個任務一個 worktree）；每個任務在建立時仍可覆寫其工作區。管理專案請使用 ',
  projectHintCmd: 'hermes project',
  createBoard: '建立面板',
  orchestratorProfile: '編排者設定檔',
  defaultAssignee: '預設負責人',
  defaultParen: '（預設）',
  autoDecompose: '自動分解分類任務',
  profileDescriptions: '設定檔說明',
  profileDescriptionsHint: '說明用於引導分解器的路由。可用輔助模型自動產生，或自行填寫。',
  profileGoodAt: '這個設定檔擅長什麼？',
  auto: '自動',
  notify: {
    completedTitle: '任務已完成',
    blockedTitle: '任務受阻 — 需要你的輸入',
    blockLoopTitle: '任務已轉入分類 — 需要人工決定',
    gaveUpTitle: '任務已停止',
    gaveUpBody: 'Hermes 無法完成這個任務。開啟看板查看原因並重新指派。',
    crashedTitle: '任務遇到問題 — Hermes 將自動重試',
    timedOutTitle: '任務耗時過長 — Hermes 將自動重試',
    openKanban: '開啟看板',
    artifacts: (n: number) => `${n} 個產物`
  }
}

const de: MinuteMessages & Partial<KanbanMessages> = {
  description: 'Beschreibung',
  editDescription: 'Beschreibung bearbeiten',
  cancelEdit: 'Bearbeitung abbrechen',
  save: 'Speichern',
  noDescription: 'Noch keine Beschreibung.',
  result: 'Ergebnis',
  latestSummary: 'Letzte Zusammenfassung',
  comments: n => `Kommentare · ${n}`,
  commentsHelpRunning:
    'Der Worker erhält deine Nachricht in wenigen Sekunden. „Mit Hinweis neu starten“ startet die Aufgabe mit deinem Hinweis von vorn.',
  commentsHelp: 'Der Worker liest die Kommentare, sobald er die Aufgabe übernimmt.',
  send: 'Senden',
  comment: 'Kommentieren',
  messageWorker: 'Nachricht an den laufenden Worker…',
  addComment: 'Kommentar hinzufügen…',
  deliveredLive: 'Der Worker erhält die Nachricht in wenigen Sekunden.',
  requeueWithNote: 'Mit Hinweis neu starten',
  notePosted: 'Hinweis gesendet und Aufgabe erneut eingereiht',
  activity: n => `Aktivität · ${n}`,
  runs: n => `Läufe · ${n}`,
  workerLog: 'Worker-Log',
  progress: n => `Fortschritt · ${n}`,
  progressHelp:
    'Ergebnisse aus den letzten 100 Nachrichten des jüngsten Laufs, nach Minuten gruppiert. Neueste zuerst, in Ortszeit.',
  recentResults: 'Letzte Ergebnisse',
  showAllResults: 'Alle anzeigen',
  minuteFiles: {
    failed: 'Fehler in',
    changed: 'Geändert',
    created: 'Erstellt',
    deleted: 'Gelöscht',
    read: 'Gelesen',
    matches: 'Treffer in'
  },
  minute: {
    openParents: n => (n === 1 ? 'Geprüfte Karte wartet auf 1 Vorgänger' : `Geprüfte Karte wartet auf ${n} Vorgänger`),
    blocked: () => 'Karte blockiert',
    cardDone: () => 'Karte abgeschlossen',
    commented: n => (n === 1 ? 'Kommentar hinzugefügt' : `${n} Kommentare hinzugefügt`),
    subtasksDone: n => (n === 1 ? '1 Teilaufgabe erledigt' : `${n} Teilaufgaben erledigt`),
    subtasksFailed: n => (n === 1 ? '1 Teilaufgabe fehlgeschlagen' : `${n} Teilaufgaben fehlgeschlagen`),
    committed: n => (n === 1 ? 'Commit erstellt' : `${n} Commits erstellt`),
    diffFiles: n => (n === 1 ? '1 Datei im Diff' : `${n} Dateien im Diff`),
    consoleErrors: (n, w) =>
      n || w
        ? `Konsole · ${n} Fehler, ${w} ${w === 1 ? 'Warnung' : 'Warnungen'}`
        : 'Konsole ohne Fehler oder Warnungen',
    elements: n => (!n ? 'Kein Element gefunden' : n === 1 ? '1 Element gefunden' : `${n} Elemente gefunden`),
    screenshots: n => (n === 1 ? 'Screenshot erstellt' : `${n} Screenshots erstellt`),
    sources: n => (n === 1 ? '1 Webtreffer' : `${n} Webtreffer`),
    lintFailed: () => 'Lint-Prüfung fehlgeschlagen',
    failed: n => (n === 1 ? '1 Test fehlgeschlagen' : `${n} Tests fehlgeschlagen`),
    buildFailed: () => 'Build fehlgeschlagen',
    errors: n => `${n} Fehler`,
    passed: n => (n === 1 ? '1 Test bestanden' : `${n} Tests bestanden`),
    built: () => 'Build erfolgreich',
    changed: n => (n === 1 ? '1 Änderung vorgenommen' : `${n} Änderungen vorgenommen`),
    completed: (n, total) => `${n} von ${total} Schritten erledigt`,
    delegated: n => (n === 1 ? '1 Teilaufgabe abgegeben' : `${n} Teilaufgaben abgegeben`),
    inspected: n => (n === 1 ? '1 Sichtprüfung' : `${n} Sichtprüfungen`),
    matches: n => `${n} Treffer gefunden`,
    read: n => (n === 1 ? '1 Datei gelesen' : `${n} Dateien gelesen`),
    researched: n => (n === 1 ? '1 Seite geprüft' : `${n} Seiten geprüft`),
    searched: n => (n === 1 ? '1 Suche' : `${n} Suchen`),
    reviewed: () => 'Vorgaben geprüft'
  }
}

/** Registered via `ctx.i18n.register` at plugin load (disposer tracked). */
export const KANBAN_LOCALES: PluginLocaleBundles = { en, de, ja, zh, 'zh-hant': zhHant }

// Bind the message SHAPE to a plugin translator: string leaves resolve now,
// function leaves forward their args through t(path, …). One tiny generic
// instead of a hand-written accessor per key.
type Bound<T> = {
  [K in keyof T]: T[K] extends (...args: infer A) => string
    ? (...args: A) => string
    : T[K] extends object
      ? Bound<T[K]>
      : string
}

function bind<T extends object>(t: PluginTranslate, template: T, prefix = ''): Bound<T> {
  const out = {} as Record<string, unknown>

  for (const [key, value] of Object.entries(template)) {
    const path = prefix ? `${prefix}.${key}` : key
    out[key] =
      typeof value === 'function'
        ? (...args: unknown[]) => t(path, ...args)
        : value && typeof value === 'object'
          ? bind(t, value as object, path)
          : t(path)
  }

  return out as Bound<T>
}

export type KanbanText = Bound<KanbanMessages>

/** The kanban strings for the active locale — one hook every component reads. */
export function useKanban(): KanbanText {
  const t = usePluginI18n('kanban')

  return useMemo(() => bind(t, en), [t])
}

// Column labels/help live in i18n; unknown backend statuses fall back to the id.
export const columnLabel = (k: KanbanText, name: string) => k.col[name as keyof KanbanText['col']]?.label ?? name
export const columnHelp = (k: KanbanText, name: string) => k.col[name as keyof KanbanText['col']]?.help ?? ''
export const lockedReason = (k: KanbanText, name: string) => k.locked[name as keyof KanbanText['locked']] ?? ''
