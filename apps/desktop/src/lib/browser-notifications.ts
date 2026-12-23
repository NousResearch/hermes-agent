/**
 * The Webapp's half of `hermesDesktop.notify`: what Electron's notification IPC
 * does in main, done with the browser's Notification API.
 *
 * Notifications show through a service worker registration
 * (`public/notification-worker.js`, at the Webapp's base path): mobile browsers
 * throw from `new Notification()` and show only what a registration shows. The
 * worker routes a click back to a Webapp tab, which opens the session here. The
 * constructor stays for a browser that runs no worker (a desktop Firefox
 * private window), where it still works; where it throws too, notify answers
 * false rather than rejecting.
 *
 * Permission is asked only from a click in Settings (browsers ignore or
 * penalise prompts that no gesture started), so an event arriving before the
 * user opted in shows nothing here and the tab-title flash carries it alone.
 * The API needs a secure context: Tailscale serve (https) and localhost have
 * it, a plain-http LAN address does not.
 */

import { LOCAL_CONNECTION_ID, randomUuid } from '@hermes/shared'

import { sessionWindowKey } from '@/lib/browser-window'
import { browserLaunchProfileOrDefault } from '@/lib/platform'
import { flagTabAttention } from '@/store/browser-tab-attention'
import { $connection } from '@/store/session'
import { runtimeSessionOwner } from '@/store/session-states'
import { windowConnectionOverride, windowProfileOverride } from '@/store/windows'

export type BrowserNotificationPermission = 'default' | 'denied' | 'granted' | 'insecure' | 'unsupported'

/** At the root of the Webapp's dist, so the worker's scope is the Webapp's base path. */
const WORKER_SCRIPT = 'notification-worker.js'
/** What the worker posts to the tab a click brings forward (public/notification-worker.js). */
const FOCUS_SESSION_MESSAGE = 'hermes:focus-session'
/** The worker's question, when a click has several tabs to choose from: which id does this tab put in its
 *  notifications. */
const TAB_QUERY = 'hermes:tab-query'
/** Asks the active worker for this tab's WindowClient.id so clicks identify it even while suspended. */
const CLIENT_ID_QUERY = 'hermes:client-id'
const CLIENT_ID_TIMEOUT_MS = 250
/** Non-secret notifier id kept in sessionStorage so a reload still answers clicks on earlier alerts. */
const TAB_ID_STORAGE_KEY = 'hermes.webapp.notification-tab.v1'

let basePath = ''
let workerRegistration: null | Promise<null | ServiceWorkerRegistration> = null
/** The profile this tab is on now, from the browser bridge; null when it can't name one. */
let currentProfile: () => null | string = () => null
let tabId: null | string = null
let cachedClientId: null | string = null
let announcedWorker: null | ServiceWorker = null
let clientIdPromise: null | Promise<null | string> = null
let clientIdPromiseWorker: null | ServiceWorker = null
let messageListenerTarget: EventTarget | null = null
const watchedRegistrations = new WeakSet<ServiceWorkerRegistration>()

/** This tab's id in its notifications, retained in sessionStorage across same-tab reloads so
 *  the worker can still route clicks back to a reloaded launch-link tab after its WindowClient.id changes. */
function thisTab(): string {
  if (tabId) {
    return tabId
  }

  try {
    const stored = window.sessionStorage.getItem(TAB_ID_STORAGE_KEY)?.trim()

    if (stored) {
      tabId = stored

      return tabId
    }
  } catch {
    // Private contexts or disabled storage fall back to an in-memory id.
  }

  tabId = randomUuid()

  try {
    window.sessionStorage.setItem(TAB_ID_STORAGE_KEY, tabId)
  } catch {
    // Best-effort persistence across reloads.
  }

  return tabId
}

export function browserNotificationPermission(): BrowserNotificationPermission {
  if (typeof window === 'undefined') {
    return 'unsupported'
  }

  if (!window.isSecureContext) {
    return 'insecure'
  }

  return typeof Notification !== 'undefined' && typeof Notification.permission === 'string'
    ? Notification.permission
    : 'unsupported'
}

/** The live permission check `showBrowserNotification` applies, readable before anything is shown. */
export function browserNotificationsAllowed(): boolean {
  return browserNotificationPermission() === 'granted'
}

/** Call from a click handler only. */
export async function requestBrowserNotificationPermission(): Promise<BrowserNotificationPermission> {
  if (browserNotificationPermission() === 'default') {
    await Notification.requestPermission()
  }

  const permission = browserNotificationPermission()

  // Register now, so the first event finds the worker active and records this tab's client id.
  if (permission === 'granted') {
    void notificationWorker().then(reg => (reg ? resolveClientId(reg) : null))
  }

  return permission
}

export interface BrowserFocusSessionOwner {
  connectionId?: null | string
  profile?: null | string
}

type FocusSessionListener = (sessionId: string, owner?: BrowserFocusSessionOwner) => void

const focusSessionListeners = new Set<FocusSessionListener>()
/** Latest click received while no listener was mounted (e.g. between boot and React's mount effect). */
let pendingFocusSession: FocusSessionRequest | null = null

/** Same contract as Electron's `onFocusSession`: a notification click names the session to open. */
export function onBrowserFocusSession(callback: FocusSessionListener): () => void {
  focusSessionListeners.add(callback)

  if (pendingFocusSession) {
    const pending = pendingFocusSession
    pendingFocusSession = null
    callback(pending.sessionId, pending.owner)
  }

  return () => focusSessionListeners.delete(callback)
}

function focusSession(sessionId: string, owner?: BrowserFocusSessionOwner): void {
  if (focusSessionListeners.size === 0) {
    pendingFocusSession = { owner, sessionId }

    return
  }

  pendingFocusSession = null
  focusSessionListeners.forEach(listener => listener(sessionId, owner))
}

interface FocusSessionRequest {
  owner?: BrowserFocusSessionOwner
  sessionId: string
}

/** The session and optional owner a worker message asks this tab to open, or null for any other message. */
function focusSessionRequest(data: unknown): FocusSessionRequest | null {
  const message = (data ?? {}) as { owner?: unknown; sessionId?: unknown; type?: unknown }

  if (message.type !== FOCUS_SESSION_MESSAGE || typeof message.sessionId !== 'string' || !message.sessionId) {
    return null
  }

  const rawOwner =
    message.owner && typeof message.owner === 'object'
      ? (message.owner as { connectionId?: unknown; profile?: unknown })
      : null
  const connectionId =
    typeof rawOwner?.connectionId === 'string'
      ? rawOwner.connectionId
      : rawOwner?.connectionId === null
        ? null
        : undefined
  const profile =
    typeof rawOwner?.profile === 'string' ? rawOwner.profile : rawOwner?.profile === null ? null : undefined
  const owner =
    connectionId !== undefined || profile !== undefined
      ? { connectionId: connectionId ?? null, profile: profile ?? null }
      : undefined

  return { owner, sessionId: message.sessionId }
}

function handleServiceWorkerMessage(event: Event): void {
  const messageEvent = event as MessageEvent

  if ((messageEvent.data as { type?: unknown } | null)?.type === TAB_QUERY) {
    messageEvent.ports[0]?.postMessage(thisTab())

    return
  }

  const request = focusSessionRequest(messageEvent.data)

  if (request) {
    focusSession(request.sessionId, request.owner)
  }
}

function handleServiceWorkerControllerChange(): void {
  if (browserNotificationsAllowed()) {
    void notificationWorker().then(reg => (reg ? resolveClientId(reg) : null))
  }
}

/** Re-announce this tab's notifier id once an installing replacement worker activates. */
function watchWorkerUpdates(registration: ServiceWorkerRegistration): ServiceWorkerRegistration {
  if (watchedRegistrations.has(registration) || typeof registration.addEventListener !== 'function') {
    return registration
  }

  watchedRegistrations.add(registration)

  const watchPending = (pending: null | ServiceWorker | undefined) => {
    pending?.addEventListener('statechange', () => {
      if (pending.state === 'activated' && browserNotificationsAllowed()) {
        void resolveClientId(registration)
      }
    })
  }

  watchPending(registration.installing)
  watchPending(registration.waiting)
  registration.addEventListener('updatefound', () => watchPending(registration.installing))

  return registration
}

/** *registration* once a worker of it is active: `showNotification` refuses a registration without one. */
async function whenActive(registration: ServiceWorkerRegistration): Promise<ServiceWorkerRegistration> {
  const pending =
    registration.active?.state === 'activating'
      ? registration.active
      : !registration.active
        ? (registration.installing ?? registration.waiting)
        : null

  if (pending && pending.state !== 'activated') {
    await new Promise<void>((resolve, reject) => {
      pending.addEventListener('statechange', () => {
        if (pending.state === 'activated') {
          resolve()
        } else if (pending.state === 'redundant') {
          reject(new Error('The notification worker did not install'))
        }
      })
    })
  }

  return watchWorkerUpdates(registration)
}

/** The notification worker's registration once it is active, or null where this browser runs no
 *  worker. A failed registration (a dropped connection) is tried again on the next event. */
function notificationWorker(): Promise<null | ServiceWorkerRegistration> {
  if (!('serviceWorker' in navigator)) {
    return Promise.resolve(null)
  }

  if (!workerRegistration) {
    try {
      workerRegistration = Promise.resolve(
        navigator.serviceWorker.register(`${basePath}/${WORKER_SCRIPT}`, { scope: `${basePath}/` })
      )
        .then(registration => (registration ? whenActive(registration) : null))
        .catch(() => {
          workerRegistration = null

          return null
        })
    } catch {
      workerRegistration = null

      return Promise.resolve(null)
    }
  }

  return workerRegistration
}

/** This tab's browser-assigned WindowClient.id from the active worker, cached per active worker instance
 *  so a replacement worker after an update still receives this tab's sessionStorage notifier id. */
function resolveClientId(registration: ServiceWorkerRegistration): Promise<null | string> {
  const active = registration.active

  if (cachedClientId && announcedWorker === active) {
    return Promise.resolve(cachedClientId)
  }

  if (typeof active?.postMessage !== 'function' || typeof MessageChannel === 'undefined') {
    return Promise.resolve(cachedClientId)
  }

  if (clientIdPromise && clientIdPromiseWorker === active) {
    return clientIdPromise
  }

  const pending = new Promise<null | string>(resolve => {
    const { port1, port2 } = new MessageChannel()

    const finish = (id: unknown) => {
      clearTimeout(timer)
      port1.close()
      const resolved = typeof id === 'string' && id ? id : null

      if (resolved) {
        cachedClientId = resolved
        announcedWorker = active
      }

      resolve(resolved ?? cachedClientId)
    }

    const timer = setTimeout(() => finish(null), CLIENT_ID_TIMEOUT_MS)
    port1.onmessage = event => finish(event.data)

    try {
      active.postMessage({ tab: thisTab(), type: CLIENT_ID_QUERY }, [port2])
    } catch {
      finish(null)
    }
  })

  clientIdPromise = pending
  clientIdPromiseWorker = active
  void pending.finally(() => {
    if (clientIdPromise === pending) {
      clientIdPromise = null
      clientIdPromiseWorker = null
    }
  })

  return pending
}

/** Wire this tab to the notification worker at *base* (the Webapp's base path): a click it routes here
 *  opens its session, and a tab already allowed to notify registers it now, before any event. *profile*
 *  names the profile the tab is on now, for a click that finds no Webapp tab open. */
export function installBrowserNotifications(base: string, profile: () => null | string = () => null): void {
  basePath = base
  currentProfile = profile

  if (
    'serviceWorker' in navigator &&
    typeof navigator.serviceWorker?.addEventListener === 'function' &&
    messageListenerTarget !== navigator.serviceWorker
  ) {
    messageListenerTarget?.removeEventListener('message', handleServiceWorkerMessage)
    messageListenerTarget?.removeEventListener('controllerchange', handleServiceWorkerControllerChange)
    navigator.serviceWorker.addEventListener('message', handleServiceWorkerMessage)
    navigator.serviceWorker.addEventListener('controllerchange', handleServiceWorkerControllerChange)
    messageListenerTarget = navigator.serviceWorker
  }

  if (browserNotificationPermission() === 'granted') {
    void notificationWorker().then(reg => (reg ? resolveClientId(reg) : null))
  }
}

export interface BrowserNotifyPayload {
  body?: string
  /** Key shared by notifications that say ONE thing (a full disk behind N failing sessions):
   *  the OS entry it tags is replaced in place instead of stacking one per event. */
  coalesceKey?: string
  connectionId?: null | string
  focusSessionId?: string
  kind?: string
  profile?: null | string
  sessionId?: string
  silent?: boolean
  tag?: string
  title?: string
}

const PUSH_WORKER_FILE = 'hermes-notifications-sw.js'
const PUSH_WORKER_TIMEOUT_MS = 5000

async function activePushWorker(registration: ServiceWorkerRegistration, updating = false): Promise<ServiceWorker> {
  const worker = updating
    ? registration.installing ?? registration.waiting ?? registration.active
    : registration.active ?? registration.installing ?? registration.waiting

  if (!worker || worker.state === 'redundant') {
    throw new Error('Notification service worker is unavailable')
  }

  if (worker.state === 'activated') {
    return worker
  }

  return new Promise((resolve, reject) => {
    const finish = (error?: Error) => {
      clearTimeout(timer)
      worker.removeEventListener('statechange', onStateChange)

      if (error) {
        reject(error)
      } else {
        resolve(worker)
      }
    }

    const onStateChange = () => {
      if (worker.state === 'activated') {
        finish()
      } else if (worker.state === 'redundant') {
        finish(new Error('Notification service worker failed to activate'))
      }
    }

    const timer = setTimeout(
      () => finish(new Error('Notification service worker activation timed out')),
      PUSH_WORKER_TIMEOUT_MS
    )

    worker.addEventListener('statechange', onStateChange)
    onStateChange()
  })
}

export async function notificationRegistration(serviceWorker: ServiceWorkerContainer, basePath: string) {
  const root = new URL(`${basePath}/`, window.location.origin)
  const script = new URL(PUSH_WORKER_FILE, root).href

  // Dedicated Web Push sub-scope leaves app navigation and notification-worker.js untouched.
  return serviceWorker.register(script, { scope: new URL('hermes-notifications/', root).href })
}

export async function pushNotificationRegistration(basePath: string) {
  const registration = await notificationRegistration(navigator.serviceWorker, basePath)
  await registration.update()
  await activePushWorker(registration, true)

  return registration
}

export async function updateExistingNotificationWorker(registration: ServiceWorkerRegistration, basePath: string) {
  const script = new URL(PUSH_WORKER_FILE, new URL(`${basePath}/`, window.location.origin)).href

  if (registration.active?.scriptURL !== script) {
    return
  }

  await registration.update()
  await activePushWorker(registration, true)
}

/** For a browser that runs no worker: its own notification, whose click this tab handles. */
function showWithConstructor(
  title: string,
  options: NotificationOptions,
  focusSessionId?: string,
  focusOwner?: BrowserFocusSessionOwner
): void {
  const notification = new Notification(title, options)

  notification.onclick = () => {
    // A click on our own notification is the user's request to come back.
    window.focus()
    notification.close()

    if (focusSessionId) {
      focusSession(focusSessionId, focusOwner)
    }
  }
}

function resolveNotificationOwner(payload: BrowserNotifyPayload): {
  connectionId: null | string
  profile: null | string
} {
  const owner = payload.sessionId ? runtimeSessionOwner(payload.sessionId) : null
  const ownerConnectionId = owner && typeof owner === 'object' ? owner.connectionId : null
  const ownerProfile = owner && typeof owner === 'object' ? owner.profile : owner
  const connection = $connection.get()

  return {
    connectionId:
      payload.connectionId ?? ownerConnectionId ?? connection?.connectionId ?? windowConnectionOverride() ?? null,
    profile: payload.profile ?? ownerProfile ?? connection?.profile ?? windowProfileOverride() ?? null
  }
}

function buildNotificationOptions(
  payload: BrowserNotifyPayload,
  focusSessionId: string | undefined,
  owner: { connectionId: null | string; profile: null | string }
): { focusOwner: BrowserFocusSessionOwner | undefined; options: NotificationOptions } {
  const scopeTag = focusSessionId
    ? sessionWindowKey({
        connectionId: owner.connectionId,
        profile: owner.profile,
        sessionId: focusSessionId
      })
    : (payload.tag ?? '')

  const focusOwner =
    owner.connectionId || owner.profile ? { connectionId: owner.connectionId, profile: owner.profile } : undefined
  const trimmedConnectionId = owner.connectionId?.trim() || ''
  const isRelayed = Boolean(trimmedConnectionId && trimmedConnectionId !== LOCAL_CONNECTION_ID)
  const openProfile = isRelayed
    ? owner.profile?.trim() || undefined
    : owner.profile?.trim() || currentProfile()?.trim() || browserLaunchProfileOrDefault()

  const options: NotificationOptions = {
    body: payload.body,
    // The worker brings a click back to this tab; with no Webapp tab open, it opens the Webapp on this
    // notification's gateway and profile.
    data: {
      ...(isRelayed ? { connectionId: trimmedConnectionId } : {}),
      ...(focusOwner ? { focusOwner } : {}),
      focusSessionId,
      ...(openProfile ? { profile: openProfile } : {}),
      tab: thisTab()
    },
    ...(payload.silent !== undefined ? { silent: payload.silent } : {}),
    // A coalesced emitter (a full disk behind N sessions) names its own key so repeats
    // land on one entry; explicit turn tags stay distinct per submitted turn; other
    // notifications keep one OS entry per (connectionId, profile, sessionId)+kind.
    tag: payload.coalesceKey
      ? `hermes:${payload.coalesceKey}`
      : payload.kind === 'turnDone' && payload.tag
        ? `hermes:turnDone:turn:${payload.tag}`
        : `hermes:${payload.kind ?? ''}:${scopeTag}`
  }

  return { focusOwner, options }
}

/** Flash the tab, then show a browser notification when the user allowed it. True when the browser
 *  took the notification; never rejects. */
export async function showBrowserNotification(payload: BrowserNotifyPayload): Promise<boolean> {
  const title = payload.title || 'Hermes'

  flagTabAttention(title)

  if (!browserNotificationsAllowed()) {
    return false
  }

  const focusSessionId = payload.focusSessionId || payload.sessionId
  const { focusOwner, options } = buildNotificationOptions(payload, focusSessionId, resolveNotificationOwner(payload))

  // With no worker to wait for, show it in this turn: the notification is up when the dispatch
  // returns, as it was before the worker.
  const registration = 'serviceWorker' in navigator ? await notificationWorker() : null

  try {
    if (registration) {
      const clientId = await resolveClientId(registration)
      const data = clientId ? { ...(options.data as Record<string, unknown>), clientId } : options.data
      await registration.showNotification(title, { ...options, data })
    } else {
      showWithConstructor(title, options, focusSessionId, focusOwner)
    }

    return true
  } catch {
    // A mobile browser that runs no worker throws from the constructor; a registration refuses
    // once the user revoked the permission.
    return false
  }
}
