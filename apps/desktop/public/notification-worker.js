// The Webapp's notification worker, registered at the Webapp's base path by
// src/lib/browser-notifications.ts. Mobile browsers refuse `new Notification()`
// and show only what a service worker registration shows, so the Webapp shows
// its notifications through this worker's registration, and a click on one
// lands here.
//
// It has no fetch handler and caches nothing, on purpose: it never serves a
// page, so it can never keep an old renderer alive after `hermes update`.

/** What the tab a click brings forward receives; src/lib/browser-notifications.ts reads it. */
const FOCUS_SESSION_MESSAGE = 'hermes:focus-session'
/** Asks a tab for the id it puts in the notifications it shows; it answers on the port sent with it. */
const TAB_QUERY = 'hermes:tab-query'
/** Asks the worker for the calling tab's browser-assigned WindowClient.id so clicks find suspended tabs. */
const CLIENT_ID_QUERY = 'hermes:client-id'
/** How long a tab gets to answer. Firefox lets a click focus a window for one second only, and a tab that
 *  is awake answers within milliseconds. */
const TAB_ANSWER_MS = 250
/** Non-secret tab-id -> WindowClient.id map mirrored to IndexedDB so a reloaded launch-link tab
 *  remains reachable even if suspended and even after a Service Worker restart. */
const NOTIFIER_DB_NAME = 'hermes-notification-tabs'
const NOTIFIER_STORE = 'tabs'
const MAX_TRACKED_NOTIFIERS = 32
const notifierClients = new Map()
let notifierDbPromise = null
let notifierWriteChain = Promise.resolve()

function idbRequest(req) {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })
}

function openNotifierDb() {
  if (typeof self.indexedDB === 'undefined') {
    return Promise.resolve(null)
  }

  if (!notifierDbPromise) {
    notifierDbPromise = new Promise(resolve => {
      try {
        const req = self.indexedDB.open(NOTIFIER_DB_NAME, 1)
        req.onupgradeneeded = () => {
          const db = req.result
          if (!db.objectStoreNames.contains(NOTIFIER_STORE)) {
            db.createObjectStore(NOTIFIER_STORE)
          }
        }
        req.onsuccess = () => resolve(req.result)
        req.onerror = () => {
          notifierDbPromise = null
          resolve(null)
        }
      } catch {
        notifierDbPromise = null
        resolve(null)
      }
    })
  }

  return notifierDbPromise
}

async function readStoredClientIds(notifierId) {
  const db = await openNotifierDb()
  if (!db) {
    return []
  }

  try {
    const stored = await idbRequest(db.transaction(NOTIFIER_STORE, 'readonly').objectStore(NOTIFIER_STORE).get(notifierId))

    return Array.isArray(stored) ? stored.filter(id => typeof id === 'string' && id) : []
  } catch {
    return []
  }
}

async function selectNotifiersToPrune(entries, keepKey) {
  // Check ALL keys (including keepKey) so a transient tab that closed before the queued write ran
  // lands in deadKeys instead of reserving a slot and evicting a live tab.
  const ordered = [
    ...entries.filter(([key]) => key !== keepKey),
    ...entries.filter(([key]) => key === keepKey)
  ]
  const snapshotIds = new Map()
  const deadKeys = []
  const liveKeys = []

  for (const [key, idSet] of ordered) {
    const snapshot = new Set(idSet)
    snapshotIds.set(key, snapshot)
    const live = await liveWebappClients(snapshot)

    if (live.length === 0) {
      deadKeys.push(key)
    } else {
      liveKeys.push(key)
    }
  }

  const drop = []

  for (const key of deadKeys) {
    const inMem = notifierClients.get(key)
    const freshArrival = inMem && [...inMem].some(id => !snapshotIds.get(key)?.has(id))
    if (!freshArrival) {
      drop.push(key)
    }
  }

  const excessLive = liveKeys.length - MAX_TRACKED_NOTIFIERS

  if (excessLive > 0) {
    drop.push(...liveKeys.slice(0, excessLive))
  }

  return drop
}

async function pruneOverflowNotifiers(db, keepKey, keys) {
  // Read candidate id lists inside one readonly IDB transaction before any non-IDB clients.get() awaits,
  // because real IndexedDB transactions auto-commit once yielded to non-IDB promises.
  const readStore = db.transaction(NOTIFIER_STORE, 'readonly').objectStore(NOTIFIER_STORE)
  const storedLists = await Promise.all(keys.map(key => idbRequest(readStore.get(key)).catch(() => [])))
  const entries = keys.map((key, idx) => {
    const raw = storedLists[idx]

    return [key, new Set(Array.isArray(raw) ? raw.filter(id => typeof id === 'string' && id) : [])]
  })
  const drop = await selectNotifiersToPrune(entries, keepKey)

  if (drop.length === 0) {
    return
  }

  for (const key of drop) {
    notifierClients.delete(key)
  }

  const deleteStore = db.transaction(NOTIFIER_STORE, 'readwrite').objectStore(NOTIFIER_STORE)
  await Promise.all(drop.map(key => idbRequest(deleteStore.delete(key)).catch(() => undefined)))
}

async function pruneInMemoryNotifiers(keepKey) {
  if (notifierClients.size <= MAX_TRACKED_NOTIFIERS) {
    return
  }

  const drop = await selectNotifiersToPrune([...notifierClients.entries()], keepKey)

  for (const key of drop) {
    notifierClients.delete(key)
  }
}

async function writeStoredClientIds(notifierId, ids) {
  const db = await openNotifierDb()
  if (!db) {
    return
  }

  try {
    const store = db.transaction(NOTIFIER_STORE, 'readwrite').objectStore(NOTIFIER_STORE)

    if (ids.length === 0) {
      await idbRequest(store.delete(notifierId))

      return
    }

    await idbRequest(store.put(ids, notifierId))
    const keys = typeof store.getAllKeys === 'function' ? await idbRequest(store.getAllKeys()) : null

    if (Array.isArray(keys) && keys.length > MAX_TRACKED_NOTIFIERS) {
      await pruneOverflowNotifiers(db, notifierId, keys)
    }
  } catch {
    // Private contexts or quota limits fall back to the in-memory map.
  }
}

async function liveWebappClients(ids) {
  if (ids.size === 0 || typeof self.clients.get !== 'function') {
    return []
  }

  const idList = [...ids]
  const resolved = await Promise.all(idList.map(id => self.clients.get(id)))
  const live = []

  for (let i = 0; i < idList.length; i += 1) {
    const client = resolved[i]
    if (client && isWebappPage(client.url)) {
      live.push({ client, id: idList[i] })
    }
  }

  return live
}

function recordNotifierClient(notifierId, clientId) {
  const current = notifierClients.get(notifierId) ?? new Set()
  current.add(clientId)
  notifierClients.delete(notifierId)
  notifierClients.set(notifierId, current)

  const task = notifierWriteChain.then(async () => {
    const merged = new Set([
      ...(await readStoredClientIds(notifierId)),
      ...(notifierClients.get(notifierId) ?? []),
      clientId
    ])
    const live = await liveWebappClients(merged)
    const fresh = [...(notifierClients.get(notifierId) ?? [])].filter(id => !merged.has(id))

    if (live.length === 0 && typeof self.clients.get === 'function') {
      // The registering tab already closed before the queued write ran: drop the dead entry instead
      // of writing it and evicting a live tab under the cap.
      if (fresh.length === 0) {
        notifierClients.delete(notifierId)
        await writeStoredClientIds(notifierId, [])
      }

      return
    }

    const kept = live.length > 0 ? live.map(entry => entry.id) : [...merged]

    if (live.length === 0 && !kept.includes(clientId)) {
      kept.push(clientId)
    }

    const next = [...new Set([...kept, ...fresh])]
    notifierClients.set(notifierId, new Set(next))
    await writeStoredClientIds(notifierId, next)
    await pruneInMemoryNotifiers(notifierId)
  })

  notifierWriteChain = task.catch(() => undefined)

  return notifierWriteChain
}

async function recordedNotifierTab(notifierId) {
  await notifierWriteChain
  const merged = new Set([...(notifierClients.get(notifierId) ?? []), ...(await readStoredClientIds(notifierId))])
  if (merged.size === 0 || typeof self.clients.get !== 'function') {
    return { ambiguous: false, tab: null }
  }

  const live = await liveWebappClients(merged)
  const liveIdSet = new Set(live.map(entry => entry.id))
  const staleIds = [...merged].filter(id => !liveIdSet.has(id))

  if (staleIds.length > 0) {
    const prune = notifierWriteChain.then(async () => {
      const latest = new Set([...(await readStoredClientIds(notifierId)), ...(notifierClients.get(notifierId) ?? [])])
      for (const stale of staleIds) {
        latest.delete(stale)
      }

      const next = [...latest]
      if (next.length === 0) {
        notifierClients.delete(notifierId)
      } else {
        notifierClients.set(notifierId, latest)
      }

      await writeStoredClientIds(notifierId, next)
    })

    notifierWriteChain = prune.catch(() => undefined)
  }

  if (live.length === 1) {
    return { ambiguous: false, tab: live[0].client }
  }

  return { ambiguous: live.length > 1, tab: null }
}

// An update takes over at once: there is no page state to hand over.
self.addEventListener('install', () => self.skipWaiting())

self.addEventListener('message', event => {
  if (event.data?.type !== CLIENT_ID_QUERY) {
    return
  }

  const sourceId = typeof event.source?.id === 'string' && event.source.id ? event.source.id : null
  event.ports?.[0]?.postMessage(sourceId)

  const notifierId = typeof event.data?.tab === 'string' ? event.data.tab.trim() : ''

  if (notifierId && sourceId) {
    const task = recordNotifierClient(notifierId, sourceId)
    if (typeof event.waitUntil === 'function') {
      event.waitUntil(task)
    }
  }
})

self.addEventListener('notificationclick', event => {
  event.notification.close()
  event.waitUntil(openHermes(event.notification.data ?? {}))
})

/** Whether *url* is a Webapp tab: its base path, with or without the trailing slash, or its index.html. The
 *  app routes in the hash, so its address never leaves that path; the sign-in and launch pages under it
 *  can't open a chat. */
function isWebappPage(url) {
  const base = new URL(self.registration.scope).pathname.replace(/\/$/, '')
  const { pathname } = new URL(url)

  return pathname === base || pathname === `${base}/` || pathname === `${base}/index.html`
}

/** The id *tab* puts in its notifications, or null when it does not answer in time (a frozen tab). */
function tabIdOf(tab) {
  return new Promise(resolve => {
    const { port1, port2 } = new MessageChannel()

    const answer = id => {
      clearTimeout(timer)
      port1.close()
      resolve(id)
    }

    const timer = setTimeout(() => answer(null), TAB_ANSWER_MS)
    port1.onmessage = event => answer(event.data)
    tab.postMessage({ type: TAB_QUERY }, [port2])
  })
}

/** Of *tabs*, the unique tab answering *id* (including a reloaded tab whose sessionStorage kept its id),
 *  or null when zero or multiple tabs (e.g. duplicated tabs cloning sessionStorage) answer *id*. */
async function exactNotifierTab(tabs, id) {
  const answers = await Promise.all(tabs.map(tabIdOf))
  const matches = tabs.filter((_, i) => answers[i] === id)

  return matches.length === 1 ? matches[0] : null
}

/** The chat URL for cold opens (matching sessionRoute() and secondaryWindowOwnerRoute()). */
function ownerUrl(conn, owner, session) {
  const params = new URLSearchParams()

  if (conn && conn !== 'local') {
    params.set('win', 'secondary')
    params.set('connectionId', conn)
  }

  if (owner) {
    params.set('profile', owner)
  }

  const query = params.toString() ? `?${params.toString()}` : ''

  return `${self.registration.scope}${query}${session ? `#/${encodeURIComponent(session)}` : ''}`
}

/** Post the focus request (when the notification names a session) and bring *tab* forward.
 *  Returns false when the tab is gone or refuses focus: the click then keeps looking. */
async function focusTab(tab, session, focusOwner) {
  try {
    // The message goes first: the tab opens the session while the browser brings it forward.
    if (session) {
      const message = { sessionId: session, type: FOCUS_SESSION_MESSAGE }

      if (focusOwner && typeof focusOwner === 'object') {
        message.owner = focusOwner
      }

      tab.postMessage(message)
    }

    await tab.focus()
  } catch {
    // The browser dropped the tab (or its focus) between lookup and here; try the next candidate.
    return false
  }

  return true
}

/** Open the captured owner URL from notificationclick. A browser without the click's user
 *  activation left refuses; that ends the click, it must not reject the click's waitUntil. */
async function openOwnerUrl(url) {
  try {
    await self.clients.openWindow(url)
  } catch {
    // No activation left to open a window with: the notification still closes.
  }
}

/** Bring forward the exact Webapp tab that showed the notification (first by captured WindowClient.id
 *  so suspended mobile tabs need no JS query, then by exact sessionStorage notifier id so reloaded
 *  launch-link tabs keep their grant), else open the captured owner URL directly from notificationclick
 *  (preserving OS user activation instead of guessing an unrelated or silent tab). */
async function openHermes({ clientId, connectionId, focusOwner, focusSessionId, profile, tab: notifier }) {
  const session = typeof focusSessionId === 'string' && focusSessionId ? focusSessionId : ''
  const conn = typeof connectionId === 'string' ? connectionId.trim() : ''
  const owner = typeof profile === 'string' ? profile.trim() : ''
  const knownClientId = typeof clientId === 'string' ? clientId.trim() : ''
  const notifierId = typeof notifier === 'string' ? notifier.trim() : ''

  // A tab that already refused focus is gone: never post the same session request to it twice.
  const failedTabs = new Set()

  const tryFocus = async (tab, targetSession, targetOwner) => {
    if (failedTabs.has(tab) || (tab.id && failedTabs.has(tab.id))) {
      return false
    }

    if (await focusTab(tab, targetSession, targetOwner)) {
      return true
    }

    failedTabs.add(tab)

    if (tab.id) {
      failedTabs.add(tab.id)
    }

    return false
  }

  // Fast path: WindowClient.id resolves a live or suspended originating tab without running JS.
  if (knownClientId && typeof self.clients.get === 'function') {
    const byClientId = await self.clients.get(knownClientId)

    if (byClientId && isWebappPage(byClientId.url) && (await tryFocus(byClientId, session, focusOwner))) {
      return
    }
  }

  // Second fast path: if the tab reloaded (replacing WindowClient.id) and was then suspended,
  // its boot-time notifier registration still resolves its unique live WindowClient.id without JS.
  let ambiguousNotifier = false

  if (notifierId) {
    const recorded = await recordedNotifierTab(notifierId)

    ambiguousNotifier = recorded.ambiguous

    if (recorded.tab && (await tryFocus(recorded.tab, session, focusOwner))) {
      return
    }
  }

  // Focused first, then by most recent focus. A tab opened before this worker registered is not
  // controlled by it, and still counts.
  const windows = await self.clients.matchAll({ includeUncontrolled: true, type: 'window' })
  const tabs = windows.filter(client => isWebappPage(client.url))

  if (notifierId) {
    const exact = !ambiguousNotifier && tabs.length > 0 ? await exactNotifierTab(tabs, notifierId) : null

    if (exact && (await tryFocus(exact, session, focusOwner))) {
      return
    }

    // No open tab confirmed this notifier id (closed or suspended without a live clientId match):
    // open the captured owner URL from notificationclick for session alerts; for session-less alerts
    // (Settings test notification), focus any remaining Webapp tab.
    if (!session) {
      for (const tab of tabs) {
        if (await tryFocus(tab, '', null)) {
          return
        }
      }
    }

    await openOwnerUrl(ownerUrl(conn, owner, session))

    return
  }

  for (const tab of tabs) {
    if (await tryFocus(tab, session, focusOwner)) {
      return
    }
  }

  await openOwnerUrl(ownerUrl(conn, owner, session))
}
