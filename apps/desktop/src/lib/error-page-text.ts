import { translateNow } from '@/i18n'

// The transports reject a failed request as "<status>: <body>" (browser-transport.ts BrowserApiError,
// electron/api-transport.ts httpStatusError), and Electron's IPC wraps that once more.
const IPC_WRAPPER = /^Error invoking remote method '[^']+': Error: /
const STATUS_PREFIX = /^(\d{3}):\s*/
const HTML_PAGE = /^\s*<(?:!doctype\s+html|html|head|body|title)[\s>]/i

/** Read the HTTP status and body from either the browser or Electron IPC transport. */
export function transportErrorParts(error: unknown) {
  const raw = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const message = raw.replace(IPC_WRAPPER, '')
  const status = STATUS_PREFIX.exec(message)
  const body = status ? message.slice(status[0].length) : message

  return { body, status: status ? Number(status[1]) : null }
}

/**
 * A proxy or load balancer in front of a gateway (a hosted machine waking or down) answers with its
 * own HTML error page instead of the gateway's JSON. That page is markup, not a reason a person can
 * act on, so it is shown as one short sentence with the HTTP status. Null for every other error.
 */
export function errorPageText(error: unknown): null | string {
  const { body, status } = transportErrorParts(error)

  if (!HTML_PAGE.test(body)) {
    return null
  }

  return translateNow('notifications.errors.errorPage', status)
}
