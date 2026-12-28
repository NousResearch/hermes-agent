/**
 * What Desktop can still say about an SSH machine while its update gate refuses every dial.
 *
 * The gate (`assertRemoteInstallUpdateClear` and its Windows twin) keeps Desktop from starting
 * Hermes beside an updater, so nothing can answer `/api/actions/hermes-update/status` until the
 * update ends. The updater's log is a plain file: it is read over the very SSH session the gate
 * just refused, travels on the refusal, and answers that one read-only request.
 */

import { machineUpdatingMessage, updatingMachine } from '../../shared/src/machine-updating'

import { expandRemotePath } from './remote-lifecycle'

interface SshUpdateProgress {
  actionId: null | string
  lines: string[]
  /** Seconds since the log last grew, on that machine's clock; null when it has no log to go by. */
  quietS: null | number
  stalled?: boolean
}

// A live updater can still hang. Its longest silent steps (dependency install, builds) stay well under
// the first bound; the second ends the wait where no log can be read (Windows) or one never ends.
const UPDATE_QUIET_MAX_S = 15 * 60
const UPDATE_WAIT_MAX_MS = 60 * 60_000
// Refusals further apart than this belong to separate waits.
const UPDATE_WAIT_GAP_MS = 10 * 60_000

const PROGRESS_TIMEOUT_MS = 8_000
const UPDATE_STATUS_PATH = /^\/api\/actions\/hermes-update\/status(?:\?|$)/

/**
 * `python3 - <hermes home>`: the running update's log tail and action id as one JSON line. Only the
 * host's own Python and files, like the gate. The log belongs to the profile whose backend started
 * the update, so the newest one written since the marker's `started_at` is this run's; an update
 * run in a terminal writes only the root `update.log`, which names no action.
 */
const SSH_UPDATE_PROGRESS_PY = String.raw`
import glob,json,os,re,sys,time
home=sys.argv[1];parent=os.path.dirname(home)
root=os.path.dirname(parent) if os.path.basename(parent)=='profiles' else home
def tail(path,limit):
    try:
        with open(path,'rb') as stream:
            size=os.fstat(stream.fileno()).st_size
            stream.seek(max(0,size-limit))
            lines=stream.read().decode('utf-8','replace').splitlines()
            return lines[1:] if size>limit else lines
    except OSError:return []
def written(path):
    try:return os.stat(path).st_mtime
    except OSError:return -1
marker=tail(os.path.join(root,'.hermes-update-in-progress'),4096)
since=int(marker[1])-5 if len(marker)>1 and marker[1].strip().isdigit() else 0
logs=[os.path.join(root,'logs','hermes-update.log')]+glob.glob(os.path.join(glob.escape(root),'profiles','*','logs','hermes-update.log'))
log=max(logs,key=written)
action=None
if written(log)>=since:
    sidecar=tail(log[:-len('.log')]+'.action_id',4096)
    action=sidecar[0].strip() if sidecar and re.fullmatch('[0-9a-f]{32}',sidecar[0].strip()) else None
else:log=os.path.join(root,'logs','update.log')
current=since>0 and written(log)>=since
lines=tail(log,65536) if written(log)>=since else []
print(json.dumps({'actionId':action,'lines':lines[-300:],'quietS':time.time()-written(log) if current else None}))
`

async function readSshUpdateProgress(ssh: any, hermesHome?: string): Promise<SshUpdateProgress> {
  try {
    if (hermesHome) {
      const out = await ssh.exec(`python3 - ${expandRemotePath(hermesHome)}`, {
        stdinData: SSH_UPDATE_PROGRESS_PY,
        timeoutMs: PROGRESS_TIMEOUT_MS
      })

      const { actionId, lines, quietS } = JSON.parse(String(out).trim().split('\n').pop() || '')

      return { actionId: actionId || null, lines: lines.map(String), quietS }
    }
  } catch {
    // The gate proved the update is running either way; only its log is missing.
  }

  return { actionId: null, lines: [], quietS: null }
}

const waits = new Map<string, { last: number; since: number }>()

/** Whether the update refusing *machine*'s dials stopped getting anywhere, so nothing should wait for it any longer. */
function updateStalled(machine: string, quietS: null | number): boolean {
  const now = Date.now()
  const wait = waits.get(machine)
  const since = wait && now - wait.last < UPDATE_WAIT_GAP_MS ? wait.since : now

  waits.set(machine, { last: now, since })

  return (quietS ?? 0) >= UPDATE_QUIET_MAX_S || now - since >= UPDATE_WAIT_MAX_MS
}

/**
 * The error to fail a refused dial with. A gate that proved an update is running
 * (`updateRunning`) becomes the sentence naming *machine*, with the update's progress read over
 * *ssh*; anything else (an unreadable marker, a transport failure) stays as it is. A stalled update
 * gets a sentence `updatingMachine` does not match: an ordinary failure, with its bounded retries.
 */
export async function describeUpdatingMachine(error: any, ssh: any, machine: string): Promise<any> {
  // The Windows platform probe wraps its gate's refusal.
  const gate = [error, error?.cause].find(candidate => candidate?.updateRunning)

  if (!gate) {
    return error
  }

  const progress = await readSshUpdateProgress(ssh, gate.hermesHome)
  const stalled = updateStalled(machine, progress.quietS)

  const message = stalled
    ? `The Hermes update on “${machine}” seems to be stuck. Check it on that machine, then try again.`
    : machineUpdatingMessage(machine)

  return Object.assign(new Error(message), { kind: 'update-in-progress', sshUpdateProgress: { ...progress, stalled } })
}

/** The error a failed SSH bootstrap rejects with, worded by `describeUpdatingMachine`. */
export async function sshBootstrapFailure(cause: any, ssh: any, machine: string): Promise<Error> {
  const { kind, message, sshUpdateProgress } = await describeUpdatingMachine(cause, ssh, machine)

  return Object.assign(new Error(message), { isSshBootstrap: true, sshError: kind || 'unknown', sshUpdateProgress })
}

/** Boot progress for a failed primary start. A machine being updated is no failed boot: the renderer redials until it ends. */
export const startFailureProgress = (message: string, errorKind: null | string) =>
  updatingMachine(message)
    ? { error: null, errorKind: null, message, phase: 'backend.remote', running: true }
    : { error: message, errorKind, message: `Desktop boot failed: ${message}`, phase: 'backend.error', running: false }

/** Run *assertCanDial* (the managed-update gate), wording its pause as the same sentence. */
export function assertMachineNotUpdating(machine: string, assertCanDial: () => void): void {
  try {
    assertCanDial()
  } catch (error: any) {
    if (error?.code !== 'managed-update-in-progress') {
      throw error
    }

    throw Object.assign(new Error(machineUpdatingMessage(machine)), { code: error.code })
  }
}

/** The update-status answer for a request refused because that machine is updating, else null. */
export function updatingMachineStatus(request: { method?: string; path?: string } | null | undefined, error: any) {
  const progress: SshUpdateProgress | undefined = error?.sshUpdateProgress

  if (
    !progress ||
    (request?.method || 'GET').toUpperCase() !== 'GET' ||
    !UPDATE_STATUS_PATH.test(request?.path ?? '')
  ) {
    return null
  }

  return {
    ...(progress.actionId ? { action_id: progress.actionId } : {}),
    // Only a backend can cancel or force the update, and none may run now.
    can_cancel: false,
    cancelled: false,
    cancelling: false,
    // A stalled update ends the wait as a failed one; its log stays on screen.
    exit_code: progress.stalled ? 1 : null,
    lines: progress.lines,
    name: 'hermes-update',
    pid: null,
    running: !progress.stalled,
    update_marker_held: !progress.stalled,
    wait_remaining_s: null,
    waiting_for_idle: false
  }
}

/** *response*, or the update's own status when it was refused because that machine is updating. */
export const answerUpdateStatus = (request: any, response: Promise<any>): Promise<any> =>
  response.catch((error: unknown) => {
    const status = updatingMachineStatus(request, error)

    if (status) {
      return status
    }

    throw error
  })
