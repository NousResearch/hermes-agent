/**
 * The surface a turn is read on, said out loud.
 *
 * The widget plugin routes a reply by the chat: a chat the Hermes app marked keeps `::widget{…}`
 * directives, and the app draws the cards. That breaks when the same chat is read here — this app
 * draws no widget directives, so the model's directive arrived as literal text on screen.
 *
 * So before each turn we tell the plugin which reader is asking: renders WITHOUT `widgets`. The
 * plugin then answers this turn in each widget's `fallback_text` while the chat stays the app's for
 * the phone's next turn. One marker per turn, keyed by the text's hash, spent once.
 *
 * Never in the way: no network wait beyond a short timeout, and every failure is swallowed — a
 * courtesy to the renderer must not cost a send.
 */

/** What this app draws. Deliberately no `widgets`: see the file comment. */
const RENDERS = ['gateway-file-images', 'markdown', 'code', 'tables'] as const

/** `<command> <json>` over `command.dispatch`, the plugin's own protocol. */
const COMMAND = 'app-widgets'
const CLIENT_ID = 'hermes-app'
const TIMEOUT_MS = 1500

/** Node's platform names → the plugin's checked vocabulary (`CLIENT_OS` / `CLIENT_DEVICES`). */
const PLATFORMS: Record<string, { os: string; device: string }> = {
  darwin: { os: 'macOS', device: 'mac' },
  linux: { os: 'Linux', device: 'desktop' },
  win32: { os: 'Windows', device: 'desktop' },
}

/** `version: 1-19 chars, digit first`; `build: 1-20 alphanumerics/dots`; `os_version: dotted digits`. */
const VERSION = /^[0-9][0-9A-Za-z.+-]{0,19}$/
const BUILD = /^[0-9A-Za-z.]{1,20}$/
const OS_VERSION = /^[0-9]{1,3}(\.[0-9]{1,3}){0,2}$/

export type WidgetMarkerRequest = (
  method: string,
  params: Record<string, unknown>,
  timeoutMs?: number,
) => Promise<unknown>

export interface WidgetClient {
  id: string
  version: string
  build: string
  os: string
  os_version: string
  device: string
  renders: string[]
}

let identity: Promise<WidgetClient | null> | null = null

function usable(value: unknown, pattern: RegExp): value is string {
  return typeof value === 'string' && pattern.test(value)
}

/**
 * The plugin takes 1-19 characters starting with a digit. A build with provenance metadata in its
 * label ("0.23.5+commit.20261129T211500Z") is reported by its release core rather than losing the
 * whole marker: which reader asked matters more than which commit built it.
 */
function normalizeVersion(value: unknown): string | null {
  if (typeof value !== 'string') {
    return null
  }

  if (usable(value, VERSION)) {
    return value
  }

  const core = /^\d+\.\d+\.\d+/.exec(value)

  return core && usable(core[0], VERSION) ? core[0] : null
}

async function withTimeout<T>(work: Promise<T>, ms: number): Promise<T | undefined> {
  let timer: ReturnType<typeof setTimeout> | undefined

  try {
    return await Promise.race([
      work,
      new Promise<undefined>(resolve => {
        timer = setTimeout(() => resolve(undefined), ms)
      }),
    ])
  } catch {
    return undefined
  } finally {
    if (timer) {clearTimeout(timer)}
  }
}

/**
 * Read once per window: the build (for the label the model reads) and the machine (for the
 * platform). A field the backend would reject is dropped with the whole marker, never guessed.
 */
async function readIdentity(): Promise<WidgetClient | null> {
  const bridge = globalThis.window?.hermesDesktop

  const [version, machine] = await Promise.all([
    bridge?.getVersion ? withTimeout(Promise.resolve(bridge.getVersion()), TIMEOUT_MS) : undefined,
    bridge?.getMachineProfile ? withTimeout(Promise.resolve(bridge.getMachineProfile()), TIMEOUT_MS) : undefined,
  ])

  const label = [version?.clientVersion, version?.baseVersion, version?.appVersion]
    .map(candidate => normalizeVersion(candidate))
    .find(candidate => candidate !== null)

  const machineKind = PLATFORMS[String(machine?.platform ?? '')]

  const build = [version?.commit?.slice(0, 12), version?.branch, 'desktop']
    .find(v => usable(v, BUILD))

  if (!label || !machineKind || !build) {return null}

  const release = machine?.release

  return {
    id: CLIENT_ID,
    version: label,
    build,
    os: machineKind.os,
    os_version: usable(release, OS_VERSION) ? release : '0',
    device: machineKind.device,
    renders: [...RENDERS],
  }
}

export function widgetClient(): Promise<WidgetClient | null> {
  identity ??= readIdentity()

  return identity
}

/** Lower-case hex SHA-256, as the plugin checks it (`[0-9a-f]{64}`). */
export async function sha256Hex(text: string): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))

  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('')
}

/**
 * File this turn's marker. Resolves either way; the send goes ahead whatever happened here.
 */
export async function fileWidgetTurnMarker(
  request: WidgetMarkerRequest,
  sessionId: string,
  text: string,
): Promise<void> {
  if (!sessionId || !text) {return}

  try {
    const client = await widgetClient()

    if (!client) {return}

    const turn = { text_sha256: await sha256Hex(text) }
    const args = { session_id: sessionId, client, turn }

    await request(
      'command.dispatch',
      { session_id: sessionId, name: COMMAND, arg: `client ${JSON.stringify(args)}` },
      TIMEOUT_MS,
    )
  } catch {
    // A marker the plugin never saw costs the reader formatting, never the message.
  }
}
