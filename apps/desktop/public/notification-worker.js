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

// An update takes over at once: there is no page state to hand over.
self.addEventListener('install', () => self.skipWaiting())

self.addEventListener('message', event => {
  if (event.data?.type === CLIENT_ID_QUERY && event.ports?.[0]) {
    event.ports[0].postMessage(event.source?.id ?? null)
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

/** Of *tabs* (most recently focused first), the one that showed the notification (*id*), else the first
 *  that did not answer and may have, else the first: another tab can still look the session up. */
async function notifyingTab(tabs, id) {
  const answers = await Promise.all(tabs.map(tabIdOf))

  return tabs.find((_, i) => answers[i] === id) ?? tabs.find((_, i) => answers[i] === null) ?? tabs[0]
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

/** Post the focus request (when the notification names a session) and bring *tab* forward. */
async function focusTab(tab, session, focusOwner) {
  // The message goes first: the tab opens the session while the browser brings it forward.
  if (session) {
    const message = { sessionId: session, type: FOCUS_SESSION_MESSAGE }

    if (focusOwner && typeof focusOwner === 'object') {
      message.owner = focusOwner
    }

    tab.postMessage(message)
  }

  await tab.focus()
}

/** Bring forward the Webapp tab that showed the notification, else open the notification's captured
 *  owner URL directly from notificationclick when the notifying tab closed (preserving user activation
 *  so cross-gateway clicks never rely on popup-blocked window.open from another tab's message handler). */
async function openHermes({ clientId, connectionId, focusOwner, focusSessionId, profile, tab: notifier }) {
  const session = typeof focusSessionId === 'string' && focusSessionId ? focusSessionId : ''
  const conn = typeof connectionId === 'string' ? connectionId.trim() : ''
  const owner = typeof profile === 'string' ? profile.trim() : ''
  const knownClientId = typeof clientId === 'string' ? clientId.trim() : ''

  // Prefer the browser-assigned WindowClient.id captured when the notification was shown: clients.get()
  // resolves a suspended mobile tab without running JS, and returns undefined once that tab has closed.
  if (knownClientId && typeof self.clients.get === 'function') {
    const originTab = await self.clients.get(knownClientId)

    if (originTab && isWebappPage(originTab.url)) {
      await focusTab(originTab, session, focusOwner)

      return
    }

    if (session) {
      await self.clients.openWindow(ownerUrl(conn, owner, session))

      return
    }
  }

  // Focused first, then by most recent focus. A tab opened before this worker registered is not
  // controlled by it, and still counts.
  const windows = await self.clients.matchAll({ includeUncontrolled: true, type: 'window' })
  const tabs = windows.filter(client => isWebappPage(client.url))

  const hasNotifier = typeof notifier === 'string' && Boolean(notifier)
  let tab = tabs[0]

  if (hasNotifier && conn && conn !== 'local' && session && tabs.length > 0) {
    const answers = await Promise.all(tabs.map(tabIdOf))
    const matched = tabs.find((_, i) => answers[i] === notifier) ?? tabs.find((_, i) => answers[i] === null)

    if (!matched) {
      await self.clients.openWindow(ownerUrl(conn, owner, session))

      return
    }

    tab = matched
  } else if (hasNotifier && tabs.length > 1) {
    // Only a choice between tabs asks: a lone local tab takes the click, as the constructor's onclick did.
    tab = await notifyingTab(tabs, notifier)
  }

  if (!tab) {
    await self.clients.openWindow(ownerUrl(conn, owner, session))

    return
  }

  await focusTab(tab, session, focusOwner)
}
