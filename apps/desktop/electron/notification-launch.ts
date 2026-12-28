import { randomUUID } from 'node:crypto'
import type { EventEmitter } from 'node:events'
import { pathToFileURL } from 'node:url'

/**
 * Windows answers a click on an MSIX toast by launching the app again; the running app's
 * `Notification` hears nothing. So the toast (and each button) carries a `hermes://` link that
 * comes back through the second-instance argv. The link names a one-time ticket for the live
 * notification, whose own `click` / `action` handlers then run. The rest of the link is what to
 * do when the ticket is unknown (app restarted, window gone): open the chat, or just the app.
 *
 * Any web page can open a `hermes://` link, so a button is only ever honoured through its
 * unguessable ticket; without one the link can do no more than open a chat.
 */
const TICKET_PARAM = 'hermes-toast'

interface LaunchableToast {
  title: string
  body: string
  silent: boolean
  icon?: string
  actions: readonly { text: string }[]
}

interface LaunchTarget {
  notification: EventEmitter
  /** Whether a window is left to run the notification's handlers. */
  reachable: () => boolean
}

// XML 1.0 forbids most control characters and unpaired surrogates (a title or body
// cut mid-emoji) outright, so they are dropped before escaping.
const xmlText = (value: string): string =>
  value
    // eslint-disable-next-line no-control-regex
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\uD800-\uDFFF\uFFFE\uFFFF]/gu, '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')

/** `…\WindowsApps\<name>_<version>_<arch>__<publisher>\…` -> `<name>_<publisher>`. */
function packageFamilyName(execPath: string): string | null {
  const match = /[\\/]([^\\/_]+)_[^\\/_]+_[^\\/_]+_[^\\/_]*_([a-z0-9]{13})[\\/]/i.exec(execPath)

  return match ? `${match[1]}_${match[2]}` : null
}

export function createNotificationLaunches(execPath: string) {
  const targets = new Map<string, LaunchTarget>()
  const family = packageFamilyName(execPath)
  // Another installed Hermes may own hermes://; the click belongs to the app that showed the toast.
  const targetApp = family ? ` protocolActivationTargetApplicationPfn="${xmlText(family)}"` : ''

  return {
    /** Toast XML whose body and buttons launch back into this app under a new `ticket`. */
    describe(toast: LaunchableToast, sessionId: string | undefined): { ticket: string; toastXml: string } {
      const ticket = randomUUID()
      const base = sessionId ? `hermes://open/${encodeURIComponent(sessionId)}` : 'hermes://launch'
      const protocol = `activationType="protocol"${targetApp}`

      const icon = toast.icon
        ? `<image placement="appLogoOverride" src="${xmlText(pathToFileURL(toast.icon, { windows: true }).href)}"/>`
        : ''

      const buttons = toast.actions.map(
        ({ text }, index) =>
          `<action content="${xmlText(text)}" arguments="${base}?${TICKET_PARAM}=${ticket}.${index}" ${protocol}/>`
      )

      return {
        ticket,
        toastXml:
          `<toast launch="${base}?${TICKET_PARAM}=${ticket}" ${protocol}>` +
          '<visual><binding template="ToastGeneric">' +
          `<text>${xmlText(toast.title)}</text><text>${xmlText(toast.body)}</text>${icon}` +
          '</binding></visual>' +
          (buttons.length ? `<actions>${buttons.join('')}</actions>` : '') +
          (toast.silent ? '<audio silent="true"/>' : '') +
          '</toast>'
      }
    },

    track(ticket: string, target: LaunchTarget): void {
      targets.set(ticket, target)
    },

    /** Forget notifications that can no longer be clicked. */
    prune(isLive: (notification: EventEmitter) => boolean): void {
      for (const [ticket, { notification }] of targets) {
        if (!isLive(notification)) {
          targets.delete(ticket)
        }
      }
    },

    /** Runs the clicked notification's handlers and returns null, or returns the link to route instead. */
    follow(url: string): string | null {
      const [link, query = ''] = url.split('?', 2)
      const [ticket, button] = (new URLSearchParams(query).get(TICKET_PARAM) ?? '').split('.')

      if (!ticket) {
        return url
      }

      const target = targets.get(ticket)
      targets.delete(ticket)

      if (!target?.reachable()) {
        return link
      }

      if (button === undefined) {
        target.notification.emit('click')
      } else {
        target.notification.emit('action', { actionIndex: Number(button) })
      }

      return null
    }
  }
}
