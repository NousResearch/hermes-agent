/**
 * The System page's "move to a single Hermes" card: `/api/gateway/migrate/backends/*` (hermes gateway
 * migrate --backends). The backend owns every fact; this module turns its JSON into plain words for a
 * non-technical reader and reads one status poll into one of the card's phases.
 *
 * The poll reading follows the same route contract as Desktop's Web Access banner; both copies are
 * meant to move into @hermes/shared together.
 *
 * The click may come from the old dashboard, which the move stops: after the swap the SAME address is
 * answered by the gateway (same routes, different sign-in cookies), so the status poll answers 401
 * there, and also when a rollback restarted the old dashboard with a new signing key. A 401 after the
 * move started means "sign in again at this same address", never "failed".
 */
import { authedFetch } from "@/lib/api";

export type RunState = "none" | "running" | "done" | "rolled_back" | "failed" | "restored";

export interface BackendMigrationStatus {
  state: RunState;
  step: string;
  steps: { name: string; state: string }[];
  message: string;
  /** May be null or empty (a refused run, or a record whose address is unknown). */
  old_address: string | null;
  new_address: string | null;
  /** Server time the run started. */
  started_at: number;
  finished_at: number | null;
  manual_steps?: string[];
  /** The background run refused to start (nothing changed); `message` says why. */
  refused?: boolean;
  /** A `running` record only: whether its process still lives. */
  alive?: boolean;
  /** A failed or rolled-back run: why, without the rollback suffix. */
  reason?: string | null;
  log_tail?: string[];
  served_by?: string;
  /** The profile the answer is about (the name `hermes -p` takes), when the home is a profile's. */
  profile?: string | null;
  /** The engine's own spelling of the commands the card shows (with its root pin). */
  commands?: MigrateCommands;
}

/** `hermes [-p NAME] gateway migrate --backends --status|--restore` and `hermes [-p NAME] webapp`, as the
 *  server spells them for this home: a profile outside the standard root needs `HERMES_HOME=ROOT` pinned,
 *  which only the engine knows. */
export interface MigrateCommands {
  status: string;
  restore: string;
  /** Absent in a response from a server that does not send it yet. */
  webapp?: string;
}

export interface BackendMigrationPlan {
  old_address: string | null;
  new_address: string | null;
  old_backend: {
    supervisor: string;
    unit: string | null;
    scope: string | null;
    pid: number | null;
    was_active: boolean;
  } | null;
  keep_webapp_address: boolean;
  copy_env_keys: string[];
  generate_secret: boolean;
  public_url: string | null;
  auth_before: { auth_required: boolean; providers: string[] } | null;
  gateway: { installed?: boolean; active?: boolean };
  linger: boolean | null;
  webapp_bundle_missing: string | null;
  /** null: the old backend's turn activity could not be read (never 0, never idle). */
  running_turns: number | null;
  blockers: string[];
  /** The blockers the user's consent clears (`force_interrupt`): a chat or a gateway the move would stop. */
  forceable_blockers?: string[];
  /** What the move stops or replaces besides the old backend, to show before the user confirms. */
  takes_over?: string[];
  unsupported: { supervisor: string | null; unit: string | null; instructions: string; steps?: string[] }[];
  notices: string[];
  nothing_to_do: boolean;
  /** An old backend was found (movable or not). A blocker alone (an unreadable config.yaml) is no
   *  finding: such a plan is not "nothing to do", yet nothing runs here. */
  found?: boolean;
  text: string[];
  /** Opaque token of what this plan would move; sent back with the apply as `expect` (the route, and the
   *  background run under its lock, refuse with `plan_changed` when the fresh plan's token differs). */
  expect_token?: string;
}

export interface BackendMigrationPlanResponse {
  exit_code: number;
  plan: BackendMigrationPlan;
  run: BackendMigrationStatus;
  profile?: string | null;
  commands?: MigrateCommands;
}

export interface ApplyFlags {
  address?: string;
  keep_webapp_address?: boolean;
  force_interrupt?: boolean;
  expect?: string;
}

export interface Refusal {
  ok: false;
  error: string;
  message: string;
  blockers?: string[];
  command?: string;
  /** `plan_changed`: the fresh plan, to show and confirm again. */
  plan?: BackendMigrationPlan;
}

export interface Started {
  ok: true;
  /** Server time the move was asked for. */
  requested_at: number;
  /** False (HTTP 202): the launcher got no answer from the background run, so it may or may not run. */
  confirmed?: boolean;
  old_address: string | null;
  new_address: string | null;
}

const ROOT = "/api/gateway/migrate/backends";

/** `localhost:9119` / `0.0.0.0:9119` → the port, for words like "on port 9119". */
export function portOf(address: string | null | undefined): string {
  const port = (address ?? "").split(":").pop() ?? "";
  return /^\d+$/.test(port) ? port : "";
}

const REPORTED_RUNS: RunState[] = ["done", "rolled_back", "failed", "running"];

/** Evidence of an old backend in the plan: never just a blocker. */
export function foundBackend(plan: BackendMigrationPlan): boolean {
  return plan.found ?? (!plan.nothing_to_do && (plan.old_backend !== null || plan.unsupported.length > 0));
}

/** True when the card should show at all: an old server was found or the last run needs reporting. */
export function cardVisible(plan: BackendMigrationPlanResponse | null): boolean {
  if (!plan) return false;
  return foundBackend(plan.plan) || REPORTED_RUNS.includes(plan.run.state);
}

/** Every `hermes …` command in *text* with `-p <profile>`: a manual step for this home must never act on
 *  another one. Commands that already name a profile, paths and unit names are left alone. */
export function qualifyCommands(text: string, profile: string | null | undefined): string {
  if (!profile) return text;
  return text.replace(/(^|[^\w./-])hermes (?!-p |--profile)/g, `$1hermes -p ${profile} `);
}

/** `hermes -p <profile> gateway migrate --backends <flag>`. `-p` is given whenever the profile is known:
 *  without it a sticky `hermes profile use` choice would pick another home. */
export function migrateCommand(
  profile: string | null | undefined,
  flag: "--restore" | "--status",
  commands?: MigrateCommands | null,
): string {
  const given = commands?.[flag === "--status" ? "status" : "restore"];
  if (given) return given;
  return `hermes ${profile ? `-p ${profile} ` : ""}gateway migrate --backends ${flag}`;
}

/** The finding, in plain words. */
export function findingSentence(plan: BackendMigrationPlan): string {
  const port = portOf(plan.old_address);
  const where = port ? `on port ${port}` : "on this computer";
  return `An older Hermes server is running ${where}. Phones and browsers that use it talk to a second copy of Hermes.`;
}

/** The dashboard's main pages, as its navigation labels them: named before a move, because the moved
 *  address serves the web app and none of them. */
export const DASHBOARD_PAGES = "Sessions, Analytics, Logs, Cron, Skills, Plugins, MCP, Channels, Pairing, Config, Keys, System";
const PAGES = `this dashboard's pages (${DASHBOARD_PAGES} and its other pages)`;

/** The server's own spelling of `hermes webapp` (a profile outside the standard root keeps its
 *  `HERMES_HOME` pin). A server from before it sent one, such as an old backend not restarted since the
 *  update, sends only the migrate commands: its spelling cannot change any more, so the same prefix is read
 *  off its restore command. With no commands at all: `hermes -p <profile> webapp`. */
export function webappCommand(profile: string | null | undefined, commands?: MigrateCommands | null): string {
  if (commands?.webapp) return commands.webapp;
  const tail = " gateway migrate --backends --restore";
  const older = commands?.restore;
  if (older?.endsWith(tail)) return `${older.slice(0, -tail.length)} webapp`;
  return `hermes ${profile ? `-p ${profile} ` : ""}webapp`;
}

// The binds the gateway's sign-in gate leaves open as local-only.
const LOCAL_ONLY = ["127.0.0.1", "[::1]", "localhost"];

function publicHost(url: string | null): string | null {
  if (!url) return null;
  try {
    return new URL(url).hostname;
  } catch {
    return url; // unreadable: never taken for a local-only one
  }
}

/** How a browser gets in afterwards, decided from the address the web app will serve and never from the
 *  older server's sign-in state: `stays` when the web app keeps its own address (it opens there the way it
 *  does today), `launch` when it takes a local-only address (it then opens only through the one-use link
 *  `hermes webapp` gives), `signIn` when that address asks for sign-in, `unknown` for a plan with no address. */
export function accessAfterMove(
  plan: BackendMigrationPlan | null | undefined,
): "launch" | "signIn" | "stays" | "unknown" {
  if (plan?.keep_webapp_address) return "stays";
  if (!plan?.new_address) return "unknown";
  const host = plan.new_address.slice(0, plan.new_address.lastIndexOf(":"));
  const url = publicHost(plan.public_url);
  return LOCAL_ONLY.includes(host) && (url === null || LOCAL_ONLY.includes(url)) ? "launch" : "signIn";
}

/** What the move does and what people will notice, one line each. */
export function impactLines(
  plan: BackendMigrationPlan,
  profile?: string | null,
  commands?: MigrateCommands | null,
): string[] {
  const lines: string[] = [];
  const same = plan.old_address && plan.old_address === plan.new_address;
  // An address the engine could not read is null: never printed, never guessed.
  const at = plan.new_address ? ` ${plan.new_address}` : " its address";
  lines.push(
    plan.keep_webapp_address
      ? `The older server is switched off; the web app stays${plan.new_address ? ` at ${plan.new_address}` : " where it is"}.`
      : same
        ? `Hermes itself takes over the same address (${plan.old_address}); nothing becomes reachable from anywhere new.`
        : `Hermes itself takes over${at}.`,
  );
  lines.push(
    plan.keep_webapp_address
      ? same
        ? `The web app stays on ${plan.new_address} and ${PAGES} are not served there.`
        : `This dashboard's address stops answering: ${PAGES} are not served at the web app's address either.`
      : `${plan.old_address ?? "This address"} then serves the Hermes web app (the browser version of Hermes Desktop), `
        + `not this dashboard: ${PAGES} are not served there.`,
  );
  const access = accessAfterMove(plan);
  if (access === "stays") {
    lines.push("The web app opens at its address the way it does today.");
  } else if (access === "launch") {
    lines.push(
      "No sign-in is set up on this loopback address, so typing or reloading it does not open the web app: "
      + `run ${webappCommand(profile, commands)} on this computer, which opens it through a one-use link.`,
    );
  } else if (plan.auth_before?.auth_required) {
    lines.push("The same username and password keep working. Everyone signs in once more afterwards.");
  } else {
    lines.push("Everyone signs in once more afterwards.");
  }
  if (plan.webapp_bundle_missing) {
    lines.push("The web app is built first; this can take a few minutes.");
  }
  if (!plan.gateway.installed) {
    lines.push("Hermes is set up to start by itself when this computer starts.");
  }
  lines.push("The address is unavailable for a few seconds during the switch.");
  // Putting things back, and the undo command, are promised only for a move Hermes carries out and records,
  // never for steps followed by hand.
  if (plan.unsupported.length === 0) lines.push("If anything goes wrong, everything is put back the way it was.");
  lines.push(
    plan.unsupported.length > 0
      ? "To keep this dashboard at this address, do not carry out the move."
      : "To keep this dashboard at this address, do not move it. After a finished move, "
        + `${migrateCommand(profile, "--restore", commands)} on this computer puts it back.`,
  );
  return lines;
}

// The engine's chat blockers, whole (a path or another blocker that merely names the flag never matches):
// running turns, unknown turn activity (its cause can name files), and the apply's own unreadable-turns one.
const RUNNING_TURNS = /^\d+ turn\(s\) are running on the old backend\. Wait for them to finish, or re-run with --force-interrupt \(they are interrupted\)\.$/;
const UNKNOWN_TURNS = /^Cannot tell whether turns are running on the old backend: [\s\S]+\. To move it, confirm it is idle, then re-run with --force-interrupt \(any running turn is interrupted\)\.$/;
const UNREADABLE_TURNS = /^The old backend's running turns cannot be read, so this command cannot prove no reply is being written in it\. Confirm it is idle, then re-run with --force-interrupt\. Nothing changed\.$/;
const STRAY_GATEWAY = /^A gateway for this home (runs|started) outside its service [\s\S]+ --force-interrupt to (allow that \(or stop it first: [^()]+\)|let the move stop it)\.$/;

/** Whether the user's consent (the Move confirmation) clears *blocker*: the plan's own list, else the
 *  engine's chat and stray-gateway blockers by their whole text. */
export function consentClears(blocker: string, plan?: Pick<BackendMigrationPlan, "forceable_blockers"> | null): boolean {
  if (plan?.forceable_blockers?.includes(blocker)) return true;
  return RUNNING_TURNS.test(blocker) || UNKNOWN_TURNS.test(blocker) || UNREADABLE_TURNS.test(blocker)
    || STRAY_GATEWAY.test(blocker);
}

/** Blocker text from the engine, with what to do. Only the engine's chat blockers can be forced; their
 *  closing remedy (the CLI flag) is replaced by what this card offers, and nothing else in the text is. */
export function blockerAdvice(blocker: string, byHand = false): { text: string; canForce: boolean } {
  // A by-hand plan cannot be moved from the card: forcing it only shows its steps.
  const running = byHand ? ". Or show the steps anyway (following them cuts those replies off)."
    : ". Or move anyway (those replies are cut off).";
  const unknownThen = byHand ? ", then show the steps anyway (following them cuts off any reply being written)."
    : ", then move anyway (any reply being written is cut off).";
  let text = blocker;
  if (RUNNING_TURNS.test(blocker)) {
    text = blocker.replace(/, or re-run with --force-interrupt \(they are interrupted\)\.$/, running);
  } else if (UNKNOWN_TURNS.test(blocker)) {
    text = blocker.replace(/, then re-run with --force-interrupt \(any running turn is interrupted\)\.$/, unknownThen);
  } else if (UNREADABLE_TURNS.test(blocker)) {
    text = blocker.replace(/, then re-run with --force-interrupt\. Nothing changed\.$/, `${unknownThen} Nothing changed.`);
  } else {
    text = blocker.replace(/ ?Re-run with --detach\.$/, "");
  }
  return { text: text.trim(), canForce: consentClears(blocker) };
}

/** The reason of a failed or rolled-back run: the route's `reason`, else the engine's message
 *  (`<reason>; rolled back, old backend verified on …`) without its rollback suffix. */
export function reasonOf(status: BackendMigrationStatus): string {
  if (status.reason) return status.reason;
  return (status.message.split("; rolled back")[0] ?? status.message).split("; rollback incomplete")[0].trim();
}

/** A rolled-back run's reason as the card shows it. A move the engine stopped before the old backend was
 *  stopped (a chat started after the preflight, or the old backend changed since the check) is shown without
 *  the step prefix, and with "try again" (the card offers it) in place of the CLI's flag or "run this command
 *  again". Other reasons are as given. */
export function rolledBackReason(reason: string): string {
  const late = /^[a-z_]+ failed: ([\s\S]+ The old backend has not been stopped(\.|; run this command again\.))$/.exec(reason);
  if (!late) return reason;
  const body = late[1];
  const stopped = " The old backend has not been stopped.";
  const blocker = body.endsWith(stopped) ? body.slice(0, -stopped.length) : "";
  if (RUNNING_TURNS.test(blocker)) {
    return blocker.replace(/, or re-run with --force-interrupt \(they are interrupted\)\.$/, ", then try again.") + stopped;
  }
  if (UNKNOWN_TURNS.test(blocker)) {
    return blocker.replace(/, then re-run with --force-interrupt \(any running turn is interrupted\)\.$/, ", then try again.")
      + stopped;
  }
  if (STRAY_GATEWAY.test(blocker)) return blocker.replace(/; re-run with --force-interrupt to let the move stop it\.$/, "; try again.") + stopped;
  if (/^the old backend changed since the check \(/.test(body)) return body.replace(/; run this command again\.$/, "; try again.");
  return reason;
}

/** The engine's per-file manual-step notes (a file put back, kept for its edits, whose backup is missing or
 *  unreadable, or that the migration stopped while writing): words to follow, not a command to copy. */
export function isFileNote(step: string): boolean {
  return / was restored from its backup \(nothing to do for it\)$/.test(step)
    || /^keep \S.* as it is \(it was edited after the migration wrote it\): /.test(step)
    || /^the backup \S.* of \S+ is missing or cannot be read: /.test(step)
    || /^the migration stopped while writing \S.*, so it may hold the migration's changes: /.test(step);
}

/** An engine step to read, not to run: the planners' prose lines (they start with `#`), the rollback's
 *  per-file notes, and its "start the old backend again the way you started it before …". Every other
 *  step the engine emits starts with the program to run (or the HERMES_HOME pin in front of `hermes`). */
export function isProseStep(step: string): boolean {
  return step.startsWith("#") || isFileNote(step)
    || step.startsWith("start the old backend again the way you started it before");
}

/** A prose step as words: without the `#` that marks it as a comment in a shell. */
export function proseText(step: string): string {
  return step.replace(/^# ?/, "");
}

/** An engine step that copies a backup over config.yaml or .env, or removes one of them (the engine's
 *  `cp <backup> <home>/config.yaml`, `cp <backup> <home>/.env && chmod <mode> <home>/.env`, `rm <home>/<name>`).
 *  Edits made to the file since the backup are lost when it runs. */
export function replacesConfigFile(step: string): boolean {
  return /^cp .+[/\\](config\.yaml|\.env)( && chmod [0-7]+ .+)?$/.test(step)
    || /^rm .+[/\\](config\.yaml|\.env)$/.test(step) && !step.startsWith("rm -f ");
}

/** The CLI's advice before steps that replace or remove config.yaml or .env, shown whenever any step does. */
export const SAVE_BOTH_WARNING = "Before running these steps, save a copy of your current config.yaml and .env: the "
  + "steps may replace or remove them. To keep changes you made to those files, merge them into any backup copy a "
  + "step copies back (before you run it), or re-apply them after the last step.";

/** The engine's account of an incomplete rollback (`<reason>; rollback incomplete: <detail>`), or "". */
export function incompleteDetail(status: BackendMigrationStatus): string {
  return (status.message.split("; rollback incomplete: ")[1] ?? "").trim();
}

/** A `running` record whose process is gone: `alive: false`, or, from a server without `alive`, the
 *  engine's own "interrupted" note on the message. */
export function runDied(status: BackendMigrationStatus): boolean {
  return status.alive === undefined ? status.message.includes("interrupted: the next run rolls it back") : !status.alive;
}

/** The card's phase. `checking`: the apply answer was lost (or the server said a move was already
 *  starting), so which run is ours is not known yet; `unknown`: still not known after the wait (check
 *  the status; never "did not start"). `stalled`: the record says running but its process is gone.
 *  `unreachable`: no answer about this run for longer than a restart takes. */
export type PollView =
  | { kind: "starting" }
  | { kind: "checking" }
  | { kind: "running"; step: string }
  | { kind: "switching" }
  | { kind: "signInAgain" }
  | { kind: "done"; address: string }
  | { kind: "rolledBack"; reason: string }
  | { kind: "manual"; reason: string; detail: string; steps: string[] }
  | { kind: "restored" }
  | { kind: "notStarted"; lines: string[] }
  | { kind: "stalled"; step: string }
  | { kind: "unknown" }
  | { kind: "unreachable" };

/** A status that belongs to the run being shown. */
export function viewOf(st: BackendMigrationStatus): PollView {
  switch (st.state) {
    case "done":
      return { kind: "done", address: st.new_address ?? "" };
    case "rolled_back":
      return { kind: "rolledBack", reason: rolledBackReason(reasonOf(st)) };
    case "failed":
      // A refused background run changed nothing: say why it did not start, not "could not be undone".
      if (st.refused) {
        const steps = st.manual_steps ?? [];
        // The CLI's own advice, true for a refused apply too: shown whenever a step replaces or removes a file.
        const warning = steps.some(replacesConfigFile) ? [SAVE_BOTH_WARNING] : [];
        return { kind: "notStarted", lines: [st.message, ...warning, ...steps] };
      }
      // What the rollback could not do (a file kept for its edits, an old backend left down), as the engine says it.
      return { kind: "manual", reason: reasonOf(st), detail: incompleteDetail(st), steps: st.manual_steps ?? [] };
    case "restored":
      return { kind: "restored" };
    case "running":
      return runDied(st) ? { kind: "stalled", step: st.step } : { kind: "running", step: st.step };
    default:
      return { kind: "starting" };
  }
}

/** Seconds after the request with no record of the new run before its outcome counts as unknown. */
export const NOT_STARTED_AFTER_SECONDS = 60;
/** Seconds without an answer about the followed run before a poll stops calling it the restart: the
 *  sum of the migration's own caps from stopping the old backend through a failed verify and rollback
 *  (port-free 30 s + gateway restart 540 s + handoff 240 s + verify 300 s + rollback stop 240 s
 *  + rollback gateway start 300 s + listener-gone 30 s + old backend start 90 s + rollback verify 60 s
 *  = 1830 s). An estimate, not a bound: a launchd restart waits for the gateway to go idle for up to
 *  the CLI's restart exit-wait budget (`agent.restart_after_turn_timeout` plus the stop envelope), and
 *  a raised drain setting outlasts the systemctl caps. */
export const UNREACHABLE_AFTER_SECONDS = 1830;

/** Which run a poll follows. `requestedAt`: the server time the apply answer named, or `null` when that
 *  answer was lost (or the server said a move was already starting); then any record newer than
 *  `previousStartedAt` (the last record seen before asking) is the run. `confirmed`: the background run
 *  said it holds the run lock; without that, "starting" reads as "finding out". */
export interface PollRef {
  previousStartedAt: number;
  requestedAt: number | null;
  confirmed?: boolean;
}

export type StatusRead =
  | { kind: "status"; status: BackendMigrationStatus }
  | { kind: "auth" }
  | { kind: "unreachable" };

export function isThisRun(status: BackendMigrationStatus, ref: PollRef): boolean {
  return ref.requestedAt === null ? status.started_at > ref.previousStartedAt : status.started_at >= ref.requestedAt - 1;
}

/** One poll. Until the new run writes its record the previous run's status is still on file, so only a
 *  newer record counts. Only a record says how a run went: its own refusal record ("did not start"), or
 *  its progress. No record for a minute is never taken as "did not start": it is unknown, and the card
 *  offers a status check. `quietSeconds`: time since the last answer about this run. */
export function readPoll(
  read: StatusRead,
  ref: PollRef,
  timing: { quietSeconds: number; sinceSeconds: number },
): PollView {
  if (read.kind === "auth") return { kind: "signInAgain" };
  if (read.kind === "status" && isThisRun(read.status, ref)) return viewOf(read.status);
  if (timing.quietSeconds > UNREACHABLE_AFTER_SECONDS) return { kind: "unreachable" };
  if (read.kind === "unreachable") return { kind: "switching" };
  if (timing.sinceSeconds > NOT_STARTED_AFTER_SECONDS) return { kind: "unknown" };
  return ref.requestedAt !== null && ref.confirmed !== false ? { kind: "starting" } : { kind: "checking" };
}

/** Still moving, or still finding out: keep polling and offer no new move. */
export function isInFlight(view: PollView | null): boolean {
  return view?.kind === "starting" || view?.kind === "running" || view?.kind === "switching" || view?.kind === "checking";
}

/** The outcome is not known: offer a check, never a new move. */
export function isUnresolved(view: PollView | null): boolean {
  return view?.kind === "signInAgain" || view?.kind === "stalled" || view?.kind === "unknown" || view?.kind === "unreachable";
}

/** What an apply answer means. `started`: the run was asked for at server time `requestedAt`;
 *  `confirmed` false (HTTP 202) when nobody confirmed it holds the run lock.
 *  `refused`: the route's own 4xx refusal body proves nothing started (an `unfinished_run` refusal names
 *  the terminal command that undoes the earlier run). `running`: a move is already starting or running
 *  here (a second click, another window), so follow the status and never apply again. `lost`: no
 *  answer, or one that proves nothing (a dropped connection, a proxy's 502, a 5xx): the status decides. */
export type ApplyOutcome =
  | { kind: "started"; requestedAt: number; confirmed: boolean }
  | { kind: "refused"; refusal: Refusal }
  | { kind: "running" }
  | { kind: "lost" };

export function applyOutcome(res: { status: number; body: Started | Refusal | null }): ApplyOutcome {
  const body = res.body;
  if ((res.status === 200 || res.status === 202) && body?.ok === true && typeof body.requested_at === "number") {
    return { kind: "started", requestedAt: body.requested_at, confirmed: res.status === 200 && body.confirmed !== false };
  }
  if (res.status < 400 || res.status >= 500 || !body || body.ok !== false || typeof body.error !== "string") {
    return { kind: "lost" };
  }
  return body.error === "already_running" ? { kind: "running" } : { kind: "refused", refusal: body };
}

const STEP_WORDS: Record<string, string> = {
  preflight: "Checking",
  manifest: "Saving how things are now",
  webapp_bundle: "Building the web app",
  write_config: "Writing the settings",
  gateway_service: "Setting Hermes up to start by itself",
  stop_old_backend: "Switching off the older server",
  start_gateway: "Starting Hermes on the same address",
  verify: "Checking the address answers",
};

export function stepWords(step: string): string {
  return STEP_WORDS[step] ?? step.replace(/_/g, " ");
}

// ── HTTP ─────────────────────────────────────────────────────────────
// authedFetch adds the page's management profile as `?profile=` (`/api/gateway` is a profile-scoped
// family), so every call acts on the profile the dashboard manages.

async function call<T>(method: string, path: string, body?: unknown): Promise<{ status: number; body: T | null }> {
  // authedFetch, not fetchJSON: a 401 here is expected after the swap and must not navigate away.
  let res: Response;
  try {
    res = await authedFetch(`${ROOT}${path}`, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    return { status: 0, body: null };
  }
  const parsed = (await res.json().catch(() => null)) as T | null;
  return { status: res.status, body: parsed };
}

async function readStatus(): Promise<StatusRead> {
  const res = await call<BackendMigrationStatus>("GET", "/status");
  if (res.status === 401 || res.status === 403) return { kind: "auth" };
  if (res.status === 200 && res.body) return { kind: "status", status: res.body };
  return { kind: "unreachable" };
}

export const backendMigrationApi = {
  /** `force_interrupt`: the read-only plan past a turn-activity blocker (a by-hand plan then lists its steps). */
  plan: (flags?: { force_interrupt?: boolean }) =>
    call<BackendMigrationPlanResponse>("GET", flags?.force_interrupt ? "/plan?force_interrupt=true" : "/plan"),
  apply: (flags: ApplyFlags) => call<Started | Refusal>("POST", "/apply", flags),
  status: readStatus,
};
