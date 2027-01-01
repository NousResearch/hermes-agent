/**
 * PREVIEW SCRIPT RUNNER REGISTRY — the one way anything in the app reaches into
 * the preview pane's guest page, the script analog of preview-nav's handle
 * registry.
 *
 * A live browser pane registers its webview's `executeJavaScript` here, keyed
 * by tab id; `activePreviewScriptRunner` resolves the ACTIVE tab among the
 * requesting session's tabs. Both guest-page features ride it — the tour tool (preview-tour.ts)
 * and the interaction tool (preview-act.ts) — so their heavy payloads stay out
 * of the pane component's static import graph and only load when used.
 *
 * Each registration also tracks its guest DOCUMENT (generation, ready): vault
 * fills (preview-vault.ts) pin one document and refuse once it is replaced.
 */

import type { PreviewOwner } from '@/store/preview-ownership'

import type { PreviewUploadRequest, PreviewUploadResult } from '../../../../electron/preview-guest-upload-types'

import { activePreviewTabFor } from './preview-active-tab'

/** Runs JS source in the pane's guest page, resolving its completion value. */
export interface PreviewScriptRunner {
  (code: string, signal?: AbortSignal): Promise<unknown>
  /** When the action this runner serves has to be answered (epoch ms). */
  until?: number
  /** Give approved files to the file field `locate` found. Missing in a browser and in an older app. */
  upload?: (request: PreviewUploadRequest) => Promise<PreviewUploadResult>
  /** Keep the same guest awake between a driven action's script/input trips. */
  withActivity?: <T>(operation: () => Promise<T>, signal?: AbortSignal) => Promise<T>
}

export interface ActivePreviewScriptRunner {
  generation: number
  runner: PreviewScriptRunner
  tabId: string
}

interface RegisteredRunner {
  generation: number
  /** The address being loaded, while `ready` is false. */
  loading?: string
  ready: boolean
  runner: PreviewScriptRunner
}

const runners = new Map<string, RegisteredRunner>()
let nextDocumentGeneration = 0

/** Register a live preview's script runner; returns an idempotent unregister. */
export function registerPreviewScriptRunner(
  tabId: string,
  runner: PreviewScriptRunner,
  options: { initiallyReady?: boolean } = {}
): () => void {
  const registration = { generation: ++nextDocumentGeneration, ready: options.initiallyReady ?? true, runner }

  runners.set(tabId, registration)

  return () => {
    if (runners.get(tabId) === registration) {
      runners.delete(tabId)
    }
  }
}

/** The script runner of the ACTIVE tab among those `owner` (the requesting
 *  session's stored id; omitted = the focused session) may see. Null = no live
 *  page behind it. */
export function activePreviewScriptRunner(owner?: PreviewOwner): PreviewScriptRunner | null {
  const tab = activePreviewTabFor(owner)

  return (tab && runners.get(tab.id)?.runner) || null
}

/** Retire bindings to the current guest document before its replacement loads. */
export function invalidatePreviewScriptRunner(tabId: string, loading?: string): void {
  const registration = runners.get(tabId)

  if (registration) {
    registration.loading = loading
    registration.ready = false
    registration.generation = ++nextDocumentGeneration
  }
}

/** Mark the live renderer as ready after Electron created its new document. */
export function markPreviewDocumentReady(tabId: string): void {
  const registration = runners.get(tabId)

  if (registration) {
    registration.ready = true
    registration.generation = ++nextDocumentGeneration
  }
}

/** Follow the Electron guest's main-frame replacement and ready boundaries, so
 *  a vault fill pinned to one document refuses once it is replaced. */
export function watchPreviewDocumentLifecycle(target: EventTarget, tabId: string | undefined): () => void {
  if (!tabId) {
    return () => {}
  }

  const onStartNavigation = (event: Event) => {
    const detail = event as Event & { isInPlace?: boolean; isMainFrame?: boolean; url?: string }

    if (detail.isMainFrame === true && detail.isInPlace !== true) {
      invalidatePreviewScriptRunner(tabId, detail.url)
    }
  }

  const onReady = () => markPreviewDocumentReady(tabId)

  // A download asks for an address and never replaces the page: loading stops
  // with the old document still there.
  const onStop = () => {
    if (previewDocumentOf(tabId)?.ready === false) {
      markPreviewDocumentReady(tabId)
    }
  }

  target.addEventListener('did-start-navigation', onStartNavigation)
  target.addEventListener('dom-ready', onReady)
  target.addEventListener('did-stop-loading', onStop)

  return () => {
    target.removeEventListener('did-start-navigation', onStartNavigation)
    target.removeEventListener('dom-ready', onReady)
    target.removeEventListener('did-stop-loading', onStop)
  }
}

/** The live document of `tabId`, or null while it is loading / not registered. */
export function previewScriptRunnerFor(tabId: string): ActivePreviewScriptRunner | null {
  const registration = runners.get(tabId)

  return registration?.ready ? { generation: registration.generation, runner: registration.runner, tabId } : null
}

/** Which document `tabId` is on, loading ones included, so an action can tell
 *  that its click replaced the page. */
export function previewDocumentOf(tabId: string): Pick<RegisteredRunner, 'generation' | 'loading' | 'ready'> | null {
  return runners.get(tabId) ?? null
}

/** The page an agent tool for `owner` acts on, paired with its exact live document. */
export function resolveActivePreviewScriptRunner(owner?: PreviewOwner): ActivePreviewScriptRunner | null {
  const tab = activePreviewTabFor(owner)

  return tab ? previewScriptRunnerFor(tab.id) : null
}

/** True only while `binding`'s tab still shows the same document through the same runner. */
export function isSamePreviewDocument(binding: ActivePreviewScriptRunner): boolean {
  const live = previewScriptRunnerFor(binding.tabId)

  return live?.runner === binding.runner && live.generation === binding.generation
}
