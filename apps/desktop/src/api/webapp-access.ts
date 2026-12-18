import { hermesApi, profileScoped } from './client'

// Web access: turn on the Webapp the gateway on THIS machine serves, for other devices, behind Nous
// sign-in. The backend owns every fact here; the pane renders /status and asks for changes.

export type WebAccessMode = 'lan' | 'public'

export interface WebAccessStatus {
  /** `webapp.enabled` in the serving gateway's config: what it serves from its next start. */
  enabled: boolean
  /** What the gateway serves now; `stopped` when none answers. */
  /** `multi_account_sign_in`: while serving behind the sign-in gate, the sign-in providers that can
   *  admit more than one account (each acts as the owner); absent when none can, or from an older gateway. */
  gateway: {
    multi_account_sign_in?: string[]
    reason: null | string
    state: 'off' | 'serving' | 'starting' | 'stopped' | 'unavailable'
    url: null | string
  }
  lan_address: null | string
  /** Who the configured web app serves; `local` is a loopback bind, reachable from this computer only. */
  mode: 'local' | null | WebAccessMode
  nous_signed_in: boolean
  port: number
  public_url: string
  /** The newest restart of this gateway exited without replacing it; `pid` is the `restart_pid` that
   *  restart answered, `reason` the last line it wrote (or its exit code). */
  restart_failure?: null | { exit_code: number; pid: number; reason: string }
  /** The Start this backend is running for the gateway, else null; absent from a backend older than
   *  this field. */
  start_progress?: null | WebAccessStartProgress
}

/** A Start in flight: the step it is on, and when it was asked for (epoch seconds). `preparing`
 *  while another Web Access change goes first; `restarting` until the restarted gateway serves the
 *  config, also after the Start's request has answered. Building the bundle can take minutes. */
export interface WebAccessStartProgress {
  started_at: number
  step: 'building' | 'preparing' | 'registering' | 'restarting'
}

/** Start/stop save the config and restart the gateway; a refused restart keeps the config.
 *  `restart_busy`: a running chat refused it. `restart_error` is the CLI's text, for logs only. */
export interface WebAccessChange extends WebAccessStatus {
  restart_busy?: boolean
  restart_error?: string
  restart_pid?: number
  restart_started: boolean
}

/** Start builds the Webapp bundle first, as `hermes webapp` does; that build waits up to 30 minutes
 *  for another build of it. */
const START_REQUEST_TIMEOUT_MS = 35 * 60_000

export function getWebAccessStatus(): Promise<WebAccessStatus> {
  return hermesApi<WebAccessStatus>({ ...profileScoped(), path: '/api/webapp-access/status' })
}

export function startWebAccess(mode: WebAccessMode, publicUrl?: string): Promise<WebAccessChange> {
  return hermesApi<WebAccessChange>({
    ...profileScoped(),
    body: { mode, public_url: publicUrl },
    method: 'POST',
    path: '/api/webapp-access/start',
    timeoutMs: START_REQUEST_TIMEOUT_MS
  })
}

export function stopWebAccess(): Promise<WebAccessChange> {
  return hermesApi<WebAccessChange>({ ...profileScoped(), method: 'POST', path: '/api/webapp-access/stop' })
}

/** One device signed in to this machine's Webapp (or dashboard) one sign-in at a time. Never a token. */
export interface WebAccessViewer {
  created_at: number
  device: string
  id: string
  kind: string
  /** Epoch seconds of the newest request or socket this device made. */
  last_contact: number
  last_ip?: null | string
  open_sockets: number
  provider: string
  revoked: boolean
  revoked_at: null | number
  scope: string
  user: string
}

/** Per sign-in provider: whether one device can be signed out alone, and if not, why. */
export interface WebAccessViewerProvider {
  individual_revocation: boolean
  provider: string
  reason: string
}

export interface WebAccessViewers {
  providers: WebAccessViewerProvider[]
  viewers: WebAccessViewer[]
}

/** The devices signed in to the listener on THIS machine. The backend answers only native Desktop on
 *  this computer (the owner), and the list is the machine's, not a profile's. */
export function getWebAccessViewers(): Promise<WebAccessViewers> {
  return hermesApi<WebAccessViewers>({ path: '/api/webapp-access/viewers' })
}

/** Sign one device out: its tokens stop working and its open sockets close. Other devices, their
 *  runs and this machine's saved connections are untouched. */
export function revokeWebAccessViewer(id: string): Promise<{ closed_sockets: number; id: string; ok: boolean }> {
  return hermesApi({ method: 'POST', path: `/api/webapp-access/viewers/${encodeURIComponent(id)}/revoke` })
}

/** Restart the gateway onto the saved config, and nothing else. */
export function restartWebAccess(): Promise<WebAccessChange> {
  return hermesApi<WebAccessChange>({ ...profileScoped(), method: 'POST', path: '/api/webapp-access/restart' })
}
