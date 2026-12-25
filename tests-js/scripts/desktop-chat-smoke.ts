import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { type ConsoleMessage, expect, type Locator, type Page } from '@playwright/test'
import { z } from 'zod'

import { MOCK_MODEL_ID, validateMockUrl } from './mock-provider-config.ts'
import { MOCK_REPLY } from './mock-server.ts'

export type ChatPhase = 'old' | 'new' | 'installed' | 'relaunch'
export type DiscoverySplashPolicy = 'dismiss' | 'forbid'
export type DismissibleDiscoverySplash = 'first-time' | 'rename'

export interface WaitForChatReadyOptions {
  discoverySplash?: DiscoverySplashPolicy
  onDiscoverySplashDismissed?: (kind: DismissibleDiscoverySplash) => void
}

export interface DiscoveryProbeState {
  composerAttached: boolean
  splashLayerAttached: boolean
  shell: string | null
  discoverySplashAttr: boolean
  splashKind: string | null
  guidanceRaw: string | null
}

export type DiscoveryDecision =
  | { kind: 'wait-render' }
  | { kind: 'ready-classic' }
  | { kind: 'ready-portal' }
  | { kind: 'wait-portal-settle' }
  | { kind: 'dismiss-splash'; splash: DismissibleDiscoverySplash; readyForEscape: boolean }
  | { kind: 'fail'; reason: string }

export interface DesktopChatSmokeOptions {
  mockUrl: string
  phase: ChatPhase
  outDir: string
  expectCommit?: string
  provenanceCommit?: string
  /** A commit the running app may report instead of expectCommit: the build a reused packaged app came from. */
  reusedBuildCommit?: string
  observePrompts?: () => Promise<readonly string[]>
  discoverySplash?: DiscoverySplashPolicy
  /** Splash already dismissed on an earlier readiness call in the same window, carried into the receipt. */
  discoverySplashDismissed?: DismissibleDiscoverySplash | null
}

export interface ChatIdentity {
  appVersion: string
  commit: string | null
  hermesRoot: string
  platform: string
  /** The resolved Hermes home (newer desktops report it; absent on older ones). */
  hermesHome?: string
}

interface SmokeWindow extends Window {
  hermesDesktop?: { getVersion: () => Promise<ChatIdentity> }
}

export interface TranscriptMessage {
  id: string
  /** Historical user roots omit the message ID; label their content identity honestly. */
  idSource?: 'legacy-user-text'
  role: string
  text: string
  streaming: boolean
  error: boolean
}

export interface DesktopChatReceipt {
  status: 'passed'
  phase: ChatPhase
  expectedCommit: string | null
  identity: ChatIdentity
  provenanceCommit: string | null
  prompt: string
  requestWitness: { index: number; prompt: string; before: number }
  transcript: { beforeIds: string[]; user: TranscriptMessage; assistant: TranscriptMessage }
  turnComplete: true
  screenshot: string
  discoverySplashDismissed?: DismissibleDiscoverySplash | null
}

const identitySchema = z.object({
  appVersion: z.string(), commit: z.string().nullable().optional(),
  hermesRoot: z.string(), platform: z.string(), hermesHome: z.string().optional(),
})

export async function readChatIdentity(page: Page): Promise<ChatIdentity> {
  const identity = identitySchema.parse(await page.evaluate(async (): Promise<ChatIdentity> => {
    // SAFETY: the driver uses a desktop page; the returned IPC data is parsed outside the renderer.
    const bridge = (window as SmokeWindow).hermesDesktop

    if (!bridge) {
      throw new Error('Desktop version bridge is unavailable')
    }

    return bridge.getVersion()
  }))

  return { ...identity, commit: identity.commit ?? null }
}

/** Old desktops do not report a commit; their caller must verify the installed runtime.
 * A reused packaged app reports the commit it was built from (`reusedBuildCommit`). */
export function assertChatCommit(identity: ChatIdentity, expected: string, provenanceCommit?: string, reusedBuildCommit?: string): void {
  if (identity.commit !== null && identity.commit !== expected && identity.commit !== reusedBuildCommit) {
    throw new Error(`Running commit ${identity.commit} does not equal expected ${expected}`)
  }

  if (provenanceCommit !== undefined && provenanceCommit !== expected) {
    throw new Error(`Verified installation commit ${provenanceCommit} does not equal expected ${expected}`)
  }

  if (identity.commit === null && provenanceCommit !== expected) {
    throw new Error('Desktop does not report a commit; verified installation provenance is required')
  }
}

export async function readMockPrompts(mockUrl: string): Promise<string[]> {
  const response = await fetch(`${validateMockUrl(mockUrl)}/__e2e__/prompts`, {
    signal: AbortSignal.timeout(5000), redirect: 'error',
  })

  if (!response.ok) {
    throw new Error(`Mock request witness returned HTTP ${response.status}`)
  }

  return z.object({ receivedPrompts: z.array(z.string()) }).parse(await response.json()).receivedPrompts
}

const GUIDANCE_LEDGER_KEY = 'hermes.desktop.guidance.v1'
const TERMINAL_SPLASH_MARKS = new Set(['seen', 'not_applicable'])
const ESCAPE_RETRY_DELAY_MS = 1_000

interface DiscoveryLedgerMarks {
  firstTimeSplash?: string
  renameSplash?: string
}

function parseDiscoveryLedger(raw: string | null): DiscoveryLedgerMarks | null {
  if (!raw) {
    return null
  }

  try {
    const parsed: unknown = JSON.parse(raw)

    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null
    }

    const record = parsed as Record<string, unknown>

    return {
      firstTimeSplash: typeof record.firstTimeSplash === 'string' ? record.firstTimeSplash : undefined,
      renameSplash: typeof record.renameSplash === 'string' ? record.renameSplash : undefined,
    }
  } catch {
    return null
  }
}

/** True once both redesign splash topics hold terminal marks (`seen` or `not_applicable`). */
export function isDiscoveryLedgerSettled(guidanceRaw: string | null): boolean {
  const ledger = parseDiscoveryLedger(guidanceRaw)

  return Boolean(
    ledger
      && TERMINAL_SPLASH_MARKS.has(ledger.firstTimeSplash ?? '')
      && TERMINAL_SPLASH_MARKS.has(ledger.renameSplash ?? ''),
  )
}

function isDismissibleSplash(kind: string | null): kind is DismissibleDiscoverySplash {
  return kind === 'first-time' || kind === 'rename'
}

/** Pure state transition for portal/classic discovery settlement before composer readiness. */
export function classifyDiscoveryState(state: DiscoveryProbeState, policy: DiscoverySplashPolicy): DiscoveryDecision {
  if (!state.composerAttached && !state.splashLayerAttached) {
    return { kind: 'wait-render' }
  }

  if (state.shell !== 'portal') {
    return { kind: 'ready-classic' }
  }

  if (state.splashLayerAttached) {
    if (state.splashKind === 'recovery') {
      return { kind: 'fail', reason: 'SignInRecovery (data-splash="recovery") is covering chat; refusing to dismiss it' }
    }

    if (isDismissibleSplash(state.splashKind)) {
      if (policy === 'forbid') {
        return { kind: 'fail', reason: `Unexpected discovery splash "${state.splashKind}" appeared when discoverySplash is "forbid"` }
      }

      return { kind: 'dismiss-splash', splash: state.splashKind, readyForEscape: state.discoverySplashAttr }
    }

    return { kind: 'fail', reason: `Unexpected splash "${state.splashKind ?? '(none)'}" inside discovery-splash-layer` }
  }

  return isDiscoveryLedgerSettled(state.guidanceRaw) ? { kind: 'ready-portal' } : { kind: 'wait-portal-settle' }
}

function formatDiscoveryState(state: DiscoveryProbeState | null): string {
  if (!state) {
    return 'discovery=(unavailable)'
  }

  const ledger = parseDiscoveryLedger(state.guidanceRaw)

  return `shell=${state.shell ?? 'classic'}, composerAttached=${state.composerAttached}, `
    + `splashLayer=${state.splashLayerAttached}, data-discovery-splash=${state.discoverySplashAttr}, `
    + `splashKind=${state.splashKind ?? 'none'}, guidance=${ledger ? JSON.stringify(ledger) : 'unset'}`
}

async function probeDiscoveryState(page: Page): Promise<DiscoveryProbeState> {
  return page.evaluate((ledgerKey: string): DiscoveryProbeState => {
    const layer = document.querySelector('[data-slot="discovery-splash-layer"]')
    const splash = layer?.querySelector('[data-splash]') ?? null
    let guidanceRaw: string | null = null

    try {
      guidanceRaw = window.localStorage.getItem(ledgerKey)
    } catch {
      guidanceRaw = null
    }

    return {
      composerAttached: document.querySelector('[data-slot="composer-root"]') !== null,
      splashLayerAttached: layer !== null,
      shell: document.documentElement.dataset.shell ?? null,
      // useRootAttribute(..., true) sets the bare attribute (value ''), so presence is the signal.
      discoverySplashAttr: document.documentElement.hasAttribute('data-discovery-splash'),
      splashKind: splash?.getAttribute('data-splash') ?? null,
      guidanceRaw,
    }
  }, GUIDANCE_LEDGER_KEY)
}

/** The splash check decided against this launch; waiting longer cannot change that. */
export class SplashVerdictError extends Error {}

/**
 * Wait until the renderer has mounted, classify classic vs redesigned Portal from the rendered DOM
 * (never an unrendered `boot.html`), and on Portal ensure discovery splashes (`first-time` or
 * `rename`) have settled and cleared before composer checks run.
 */
export async function settleDiscoverySplash(
  page: Page,
  deadline: number,
  options: WaitForChatReadyOptions = {},
): Promise<DiscoveryProbeState | null> {
  const policy: DiscoverySplashPolicy = options.discoverySplash ?? 'dismiss'
  let pendingDismissal: { splash: DismissibleDiscoverySplash; presses: number; lastPressAt: number } | null = null
  let lastState: DiscoveryProbeState | null = null
  let fatalError: string | null = null

  const remainingMs = (): number => Math.max(1, deadline - Date.now())

  await expect.poll(
    async (): Promise<'done' | 'pending'> => {
      const state = await probeDiscoveryState(page)
      lastState = state
      const decision = classifyDiscoveryState(state, policy)

      if (decision.kind === 'fail') {
        fatalError = `${decision.reason} (${formatDiscoveryState(state)})`

        return 'done'
      }

      if (decision.kind === 'ready-classic') {
        return 'done'
      }

      if (decision.kind === 'ready-portal') {
        if (pendingDismissal) {
          const ledger = parseDiscoveryLedger(state.guidanceRaw)
          const markKey = pendingDismissal.splash === 'first-time' ? 'firstTimeSplash' : 'renameSplash'

          if (ledger?.[markKey] === 'seen') {
            options.onDiscoverySplashDismissed?.(pendingDismissal.splash)
          }
        }

        return 'done'
      }

      if (decision.kind === 'dismiss-splash' && decision.readyForEscape) {
        const now = Date.now()
        const ledger = parseDiscoveryLedger(state.guidanceRaw)
        const markKey = decision.splash === 'first-time' ? 'firstTimeSplash' : 'renameSplash'

        if (!pendingDismissal || pendingDismissal.splash !== decision.splash) {
          await page.keyboard.press('Escape')
          pendingDismissal = { splash: decision.splash, presses: 1, lastPressAt: now }
        } else if (
          pendingDismissal.presses < 2
          && now - pendingDismissal.lastPressAt >= ESCAPE_RETRY_DELAY_MS
          && ledger?.[markKey] !== 'seen'
        ) {
          await page.keyboard.press('Escape')
          pendingDismissal = { splash: decision.splash, presses: 2, lastPressAt: now }
        }
      }

      return 'pending'
    },
    { timeout: remainingMs(), intervals: [100, 150, 250] },
  ).toBe('done')

  if (fatalError) {
    throw new SplashVerdictError(fatalError)
  }

  return lastState
}

/** What Electron main last reported about starting the backend. */
export interface BootReport { phase: string; progress: number; error: string | null }

interface BootWindow extends Window {
  hermesDesktop?: { getBootProgress?: () => Promise<BootReport> }
}

/** Playwright's poll gives up early when its next interval (up to 1 s) would pass the timeout. */
const POLL_EARLY_EXIT_MS = 2_000

/** Null when the page or its preload cannot answer with a numeric progress (an older desktop, a closing window). */
async function readBootReport(page: Page): Promise<BootReport | null> {
  return page.evaluate(async (): Promise<BootReport | null> => {
    // SAFETY: the desktop preload owns this bridge; a missing method reads as "no report".
    const report = await (window as BootWindow).hermesDesktop?.getBootProgress?.()

    return report && Number.isFinite(report.progress)
      ? { phase: report.phase, progress: report.progress, error: report.error }
      : null
  }).catch((): null => null)
}

/**
 * Give `attempt` `stallMs`, counted again from each time the app's boot progress
 * reaches a new high, and never past `maxMs` in total. A first launch on a slow
 * machine installs plugins and starts the gateway for longer than one budget
 * while every step completes; a boot that stops advancing, reports an error or
 * cannot be read gets exactly `stallMs`, so a hang still fails.
 */
export async function whileBootAdvances<T>(
  attempt: (timeoutMs: number) => Promise<T>,
  readBoot: () => Promise<BootReport | null>,
  { stallMs, maxMs }: { stallMs: number; maxMs: number },
): Promise<T> {
  const startedAt = Date.now()
  let advancedAt = startedAt
  let last: BootReport | null = null
  let highest: number | null = null
  let reading = false

  const deadline = (): number => Math.min(advancedAt + stallMs, startedAt + maxMs)

  // Never awaited: a blocked main process leaves the read pending forever.
  const sampler = setInterval((): void => {
    if (reading) { return }
    reading = true
    void readBoot().then((report): void => {
      reading = false

      if (!report) { return }
      last = report

      if (report.error || (highest !== null && report.progress <= highest)) { return }

      // The first sample is where the boot already was, not an advance.
      if (highest !== null) { advancedAt = Date.now() }
      highest = report.progress
    }, (): void => { reading = false })
  }, 1_000)

  try {
    for (;;) {
      const until = deadline()

      try {
        return await attempt(Math.max(1, until - Date.now()))
      } catch (error) {
        const verdict = error instanceof SplashVerdictError || (error as Error).cause instanceof SplashVerdictError

        // A splash verdict, or any failure well before the deadline, is real and not a slow boot.
        if (!verdict && Date.now() >= until - POLL_EARLY_EXIT_MS && deadline() > until) { continue }

        // TypeScript cannot see the sampler's assignment.
        const report = last as BootReport | null
        const boot = report ? `phase=${report.phase}, progress=${report.progress}, error=${report.error ?? 'none'}` : 'unavailable'
        const seconds = (from: number): number => Math.round((Date.now() - from) / 1000)
        throw new Error(`${(error as Error).message} -- after ${seconds(startedAt)}s, ${seconds(advancedAt)}s since boot last advanced (${boot})`)
      }
    }
  } finally {
    clearInterval(sampler)
  }
}

/** `waitForChatReady` for a launch whose backend may still be starting: see `whileBootAdvances`. */
export async function waitForLaunchedChat(
  page: Page, budget: { stallMs: number; maxMs: number }, options: WaitForChatReadyOptions = {},
): Promise<Locator> {
  return whileBootAdvances((timeoutMs) => waitForChatReady(page, timeoutMs, options), () => readBootReport(page), budget)
}

export async function waitForChatReady(
  page: Page,
  timeoutMs = 120_000,
  options: WaitForChatReadyOptions = {},
): Promise<Locator> {
  // The visible editor is a contentEditable div. assistant-ui also renders an
  // aria-hidden, sr-only <textarea> that carries the composer binding: it is
  // "editable" but clipped out of the viewport, so a bare `textarea` selector
  // latches onto it, sails through toBeEditable, and then can never be
  // hit-tested (225 trial-click retries, then "element is outside of the
  // viewport"). Require the editor; keep a textarea fallback only for a real,
  // non-hidden input.
  const root = page.locator('[data-slot="composer-root"]')

  const composer = root
    .locator('[contenteditable="true"]:visible, textarea:not([aria-hidden="true"]):not(.sr-only):visible')
    .first()

  const deadline = Date.now() + timeoutMs
  const remainingMs = (): number => Math.max(1, deadline - Date.now())
  let lastDiscoveryState: DiscoveryProbeState | null = null

  try {
    lastDiscoveryState = await settleDiscoverySplash(page, deadline, options)
    await composer.waitFor({ state: 'visible', timeout: remainingMs() })
    await expect(composer).toBeEditable({ timeout: remainingMs() })
    // Hit-test without scrolling: the composer's centre must reach the composer,
    // not the boot/onboarding overlay. Never use a Playwright pointer action on
    // the composer: its actionability step calls scrollIntoView (and its retries
    // cycle end/center/start alignment), which scrolls the app's overflow-hidden
    // ancestors. The v0.19.1 desktop's chat surface scrolled that way stays
    // displaced, so its composer was never hittable again (every retry hit
    // <html>, the chat surface or the composer dock, with this poll already true).
    await expect.poll(async (): Promise<boolean> => composer.evaluate(composerIsTopmost), { timeout: remainingMs() })
      .toBe(true)
  } catch (error) {
    const latestDiscovery = await probeDiscoveryState(page).catch((): DiscoveryProbeState | null => lastDiscoveryState)

    throw new Error(`${(error as Error).message} -- composer not interactable `
      + `(composer-root=${await root.count()}, contenteditable=${await root.locator('[contenteditable]').count()}, `
      + `${formatDiscoveryState(latestDiscovery)}): `
      + await composerDiagnostics(root), { cause: error })
  }

  return composer
}

/** Runs in the page: the composer's centre hits the composer, not an overlay. */
function composerIsTopmost(el: Element): boolean {
  const box = el.getBoundingClientRect()
  const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2)

  return hit !== null && el.contains(hit)
}

/** Runs in the page: keyboard input will reach the composer. */
function composerHasFocus(el: Element): boolean {
  return document.activeElement !== null && el.contains(document.activeElement)
}

/**
 * Focus the hit-tested composer without scrolling. A pointer click (page.mouse
 * or locator.click) did not reliably focus the v0.19.1 editor, and locator
 * actions scroll the app (see waitForChatReady); focus({ preventScroll }) does
 * neither, and the topmost check still proves a user could reach it.
 */
async function focusComposer(composer: Locator): Promise<void> {
  await expect.poll(async (): Promise<boolean> => composer.evaluate(composerIsTopmost), {
    timeout: 15_000, message: 'The composer must be the topmost element at its centre before typing',
  }).toBe(true)
  await composer.evaluate((el: Element): void => { (el as HTMLElement).focus({ preventScroll: true }) })
  await expect.poll(async (): Promise<boolean> => composer.evaluate(composerHasFocus), {
    timeout: 15_000, message: 'The composer must hold focus before typing',
  }).toBe(true)
}

/** What the composer actually contains, for a failure that explains itself. */
async function composerDiagnostics(root: Locator): Promise<string> {
  try {
    if (await root.count() === 0) {
      return '(no [data-slot="composer-root"] in the DOM)'
    }

    return (await root.first().evaluate((el: Element): string => el.outerHTML.slice(0, 1500)))
  } catch (error) {
    return `(diagnostics unavailable: ${(error as Error).message})`
  }
}

/** The composer's text, whether the app rendered it as a contentEditable or a real textarea. */
export async function composerText(composer: Locator): Promise<string> {
  return composer.evaluate((node: HTMLElement): string =>
    node instanceof HTMLTextAreaElement ? node.value : node.textContent ?? '')
}

export function transcriptMessages(viewports: Element[]): TranscriptMessage[] {
  return viewports.flatMap((viewport: Element): TranscriptMessage[] =>
    [...viewport.querySelectorAll('[data-message-id][data-role], [data-slot="aui_user-message-root"][data-role="user"]')]
      .map((node: Element): TranscriptMessage => {
        const id = node.getAttribute('data-message-id') ?? ''
        const role = node.getAttribute('data-role') ?? ''
        const text = node.textContent ?? ''
        // v2026.6.19's sticky user wrapper drops MessagePrimitive.Root's ID.
        // Its full text is stable across remounts, unlike a DOM index/handle.
        // The new nonce and ordered, fresh assistant ID remain mandatory.
        const legacyUser = !id && role === 'user' && node.getAttribute('data-slot') === 'aui_user-message-root'

        const message: TranscriptMessage = {
          id: legacyUser ? `legacy-user-text:${text}` : id,
          role, text,
          streaming: node.getAttribute('data-streaming') === 'true' || Boolean(node.querySelector('[data-message-streaming="true"]')),
          error: Boolean(node.querySelector('[role="alert"]')),
        }

        if (legacyUser) { message.idSource = 'legacy-user-text' }

        return message
      }))
}

async function readTranscript(page: Page): Promise<TranscriptMessage[]> {
  return page.locator('[data-slot="aui_thread-viewport"]:visible').evaluateAll(transcriptMessages)
}

/** Match an ordered new pair, never a reply carried over from an earlier checkpoint. */
export function newCompletedPair(
  messages: TranscriptMessage[], beforeIds: readonly string[], prompt: string,
): { user: TranscriptMessage; assistant: TranscriptMessage } | null {
  const userIndex = messages.findIndex((message: TranscriptMessage): boolean =>
    message.role === 'user' && message.text.includes(prompt) && !beforeIds.includes(message.id))

  const user = messages[userIndex]
  const assistant = messages[userIndex + 1]

  if (!user || !user.id || !assistant?.id || assistant.role !== 'assistant'
      || beforeIds.includes(assistant.id) || !assistant.text.includes(MOCK_REPLY)
      || assistant.streaming || assistant.error) {
    return null
  }

  return { user, assistant }
}

/** Evidence before assertion: what the renderer held when a checkpoint failed. */
async function rendererEvidence(page: Page, consoleLines: readonly string[]): Promise<string> {
  const state = await page.evaluate((): Record<string, unknown> => {
    const viewport = document.querySelector('[data-slot="aui_thread-viewport"]')
    const composer = document.querySelector('[data-slot="composer-root"]')

    return {
      url: location.href,
      threadMessageCount: document.querySelectorAll('[data-message-id][data-role]').length,
      threadText: viewport?.textContent?.slice(0, 2000) ?? null,
      composerHtml: composer?.outerHTML?.slice(0, 2000) ?? null,
      alerts: [...document.querySelectorAll('[role="alert"]')].map((node: Element): string => node.textContent?.slice(0, 400) ?? ''),
    }
  }).catch((error: Error): Record<string, unknown> => ({ error: String(error) }))

  return ['--- renderer state ---', JSON.stringify(state, null, 2), '--- renderer console ---', ...consoleLines].join('\n')
}

/** Apps prettify a model id ("mock-model" renders as "Mock Model"), so compare with case and separators folded. */
function foldModelName(text: string): string {
  return text.toLowerCase().replace(/[\s_-]+/g, ' ')
}

/**
 * Wait until the page shows the seeded mock model. Older desktops keep the
 * composer's model as renderer state and ship it as the session override on
 * session.create, so a send before the configured model has loaded goes to the
 * app's default provider and the mock never sees the prompt (v2026.7.1 sent to
 * openrouter and got a 401). The name is searched in the page text rather than
 * a selector because the chip's markup differs between app versions. An app
 * that never renders the name proceeds after the timeout and the
 * mock-received assertion still decides; the note lands in the renderer log.
 */
async function waitForMockModel(page: Page, notes: string[], timeoutMs: number = 30_000): Promise<void> {
  const wanted = foldModelName(MOCK_MODEL_ID)

  try {
    await expect.poll(
      async (): Promise<boolean> => foldModelName(await page.evaluate((): string => document.body.innerText)).includes(wanted),
      { timeout: timeoutMs },
    ).toBe(true)
  } catch {
    notes.push(`[smoke] the page never showed "${MOCK_MODEL_ID}" within ${timeoutMs}ms; sending anyway`)
  }
}

export interface ComposerLocator {
  locator: (selector: string) => ComposerLocator
  count: () => Promise<number>
  first: () => ComposerLocator
  isVisible: () => Promise<boolean>
}

export interface ComposerPage {
  locator: (selector: string) => ComposerLocator
}

const COMPOSER_ROOT_SELECTOR = '[data-slot="composer-root"]'
const COMPOSER_STOP_SELECTOR = 'button[aria-label="Stop"]:visible, button.portal-composer-stop:visible'
const COMPOSER_SEND_SELECTOR = 'button[type="submit"][aria-label="Send"]:visible'
const COMPOSER_IDLE_PRIMARY_SELECTOR = [
  'button.portal-composer-talk:visible',
  'button[aria-label="Talk to Hermes"]:visible',
  'button[aria-label="Start voice conversation"]:visible',
  COMPOSER_SEND_SELECTOR,
].join(', ')

/**
 * Wait until the active composer has no visible Stop button and exposes an
 * idle primary control (Portal Talk, Classic voice, or legacy submit Send).
 * Every locator chains off `[data-slot="composer-root"]` so buttons elsewhere
 * in the page cannot satisfy turn completion.
 */
export async function waitForComposerIdle(page: ComposerPage, timeoutMs = 90_000): Promise<void> {
  const root = page.locator(COMPOSER_ROOT_SELECTOR)
  const stop = root.locator(COMPOSER_STOP_SELECTOR)
  const idlePrimary = root.locator(COMPOSER_IDLE_PRIMARY_SELECTOR)

  await expect.poll(
    async (): Promise<{ stopCount: number; idlePrimaryVisible: boolean }> => ({
      stopCount: await stop.count(),
      idlePrimaryVisible: await idlePrimary.first().isVisible(),
    }),
    {
      timeout: timeoutMs,
      message: 'Composer must settle with 0 visible Stop controls and a visible idle primary control inside [data-slot="composer-root"]',
    },
  ).toEqual({ stopCount: 0, idlePrimaryVisible: true })
}

const SHIFTED_US_PUNCTUATION = new Set('~!@#$%^&*()_+{}|:"<>?')

interface SmokeKeyboard {
  down(key: string): Promise<void>
  press(key: string): Promise<void>
  type(text: string): Promise<void>
  up(key: string): Promise<void>
}

/**
 * Type a prompt into the focused composer while holding Shift for shifted US
 * punctuation (notably `?`). Playwright's `keyboard.type('?')` dispatches
 * `{ key: '?', code: 'Slash', shiftKey: false }`; if a cold-start session
 * restore temporarily unmounts the composer mid-typing on an older release,
 * global keybinds resolve that physical `Slash` with `shiftKey: false` to
 * soft `/` (`composer.focus`) and rewrite `?` into `/`. Uppercase letters are
 * intentionally left on `keyboard.type` so they never collide with `shift+`
 * bindings (`shift+x`, legacy `shift+n`), and keeping real `keydown` typing
 * preserves cold-start typeahead (`unclaimedTypedChars`) across route swaps.
 */
export async function typeComposerPrompt(keyboard: SmokeKeyboard, text: string): Promise<void> {
  let run = ''

  for (const ch of text) {
    if (!SHIFTED_US_PUNCTUATION.has(ch)) {
      run += ch
      continue
    }

    if (run) {
      await keyboard.type(run)
      run = ''
    }

    await keyboard.down('Shift')

    try {
      await keyboard.press(ch)
    } finally {
      await keyboard.up('Shift')
    }
  }

  if (run) {
    await keyboard.type(run)
  }
}

/** Lifecycle belongs to the caller, so this also runs inside the OLD update window. */
export async function runDesktopChatSmoke(page: Page, options: DesktopChatSmokeOptions): Promise<DesktopChatReceipt> {
  const { phase, outDir, expectCommit } = options
  fs.mkdirSync(outDir, { recursive: true })
  const receiptPath = path.join(outDir, `desktop-chat-${phase}.json`)
  const evidencePath = path.join(outDir, `desktop-chat-${phase}-renderer.log`)
  const screenshot = path.join(outDir, `desktop-chat-${phase}.png`)
  const prompt = `Hello, can you hear me? Desktop smoke ${phase} ${randomUUID()}`
  const observe = options.observePrompts ?? ((): Promise<string[]> => readMockPrompts(options.mockUrl))
  // A send the app swallows and a send the app never made look identical from
  // the mock's side; the renderer's own console is the only witness to which.
  const consoleLines: string[] = []

  const onConsole = (message: ConsoleMessage): void => {
    if (consoleLines.length >= 200) {
      return
    }

    const type = message.type()

    if (type === 'debug') {
      return
    }

    consoleLines.push(`[${type}] ${message.text().slice(0, 500)}`)
  }

  page.on('console', onConsole)

  try {
    let discoverySplashDismissed: DismissibleDiscoverySplash | null = options.discoverySplashDismissed ?? null
    const discoverySplash: DiscoverySplashPolicy = options.discoverySplash ?? (phase === 'relaunch' ? 'forbid' : 'dismiss')

    const composer = await waitForChatReady(page, undefined, {
      discoverySplash,
      onDiscoverySplashDismissed: (kind): void => { discoverySplashDismissed = kind },
    })

    await waitForMockModel(page, consoleLines)

    const identity = await readChatIdentity(page)

    if (expectCommit) { assertChatCommit(identity, expectCommit, options.provenanceCommit, options.reusedBuildCommit) }
    const beforeIds = (await readTranscript(page)).map((message: TranscriptMessage): string => message.id)
    const before = (await observe()).length
    await focusComposer(composer)
    // The app persists its composer draft across launches, so a checkpoint that
    // types on top of a restored draft can submit the PREVIOUS checkpoint's text
    // (proved: the update window's turn carried the root checkpoint's prompt) and
    // the witness never matches. Clear it deliberately and refuse to type until
    // the composer is provably empty.
    // page.keyboard types into the focused composer; locator.press/pressSequentially
    // would call element.focus() first, which can scroll the old layout too.
    await page.keyboard.press('ControlOrMeta+A')
    await page.keyboard.press('Delete')
    await expect.poll(async (): Promise<string> => composerText(composer), {
      timeout: 15_000, message: 'The composer must be empty before the checkpoint types (a restored draft must not survive)',
    }).toBe('')
    await typeComposerPrompt(page.keyboard, prompt)
    // The composer clears on submit whether or not a turn was ever started, so
    // the clear-poll below passes vacuously when the editor refused the input.
    // Prove the typing landed before trusting anything downstream of Enter.
    await expect.poll(async (): Promise<string> => composerText(composer), {
      timeout: 15_000, message: 'The composer must hold the typed prompt before Enter (did the editor accept input?)',
    }).toContain(prompt)
    // A restored chat accepts typing while its runtime reconnects. Enter is
    // deliberately ignored until Send is enabled; submit exactly once.
    const send = page.locator(COMPOSER_ROOT_SELECTOR).locator(COMPOSER_SEND_SELECTOR)
    await expect(send).toBeEnabled({ timeout: 90_000 })
    await page.keyboard.press('Enter')
    await expect.poll(async (): Promise<string> => composerText(composer),
    { timeout: 90_000, message: 'The submitted draft must clear before the idle control proves completion' }).toBe('')
    let witnessIndex = -1
    let receivedPrompt = ''
    await expect.poll(async (): Promise<boolean> => {
      const prompts = await observe()
      witnessIndex = prompts.findIndex((text: string, index: number): boolean => index >= before && text.includes(prompt))
      receivedPrompt = prompts[witnessIndex] ?? ''

      return witnessIndex >= before
    }, { timeout: 90_000, message: 'The mock must receive this checkpoint prompt after the send' }).toBe(true)
    await expect.poll(async (): Promise<boolean> => newCompletedPair(await readTranscript(page), beforeIds, prompt) !== null,
      { timeout: 90_000, message: 'A new completed assistant reply must follow the new user message' }).toBe(true)
    // An empty idle composer offers Portal Talk or Classic voice chat; older
    // desktops retain submit Send. Stop and streaming must settle even after reply text arrives.
    await waitForComposerIdle(page, 90_000)
    const pair = newCompletedPair(await readTranscript(page), beforeIds, prompt)

    if (!pair) {
      throw new Error('New transcript pair disappeared before the turn completed')
    }

    // The turn is already proven above; the picture is evidence, not a check. A stalled
    // compositor frame on a macOS runner times this capture out after a passing chat.
    await page.screenshot({ path: screenshot }).catch((error: unknown): void => {
      console.warn(`desktop chat smoke: screenshot skipped after a passing turn: ${String(error)}`)
    })

    const receipt: DesktopChatReceipt = {
      status: 'passed', phase, expectedCommit: expectCommit ?? null, identity, provenanceCommit: options.provenanceCommit ?? null, prompt,
      requestWitness: { index: witnessIndex, prompt: receivedPrompt, before },
      transcript: { beforeIds, ...pair }, turnComplete: true, screenshot, discoverySplashDismissed,
    }

    fs.writeFileSync(receiptPath, `${JSON.stringify(receipt, null, 2)}\n`)

    return receipt
  } catch (error) {
    await page.screenshot({ path: screenshot }).catch((): void => {})
    fs.writeFileSync(evidencePath, `${await rendererEvidence(page, consoleLines)}\n`)
    fs.writeFileSync(receiptPath, `${JSON.stringify({ status: 'failed', phase, expectedCommit: expectCommit ?? null, prompt, error: String(error) }, null, 2)}\n`)
    throw error
  } finally {
    page.off('console', onConsole)
  }
}