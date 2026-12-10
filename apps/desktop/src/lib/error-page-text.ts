import { translateNow } from '@/i18n'

// The transports reject a failed request as "<status>: <body>" (browser-transport.ts BrowserApiError,
// electron/api-transport.ts httpStatusError), and Electron's IPC wraps that once more.
const IPC_WRAPPER = /^Error invoking remote method '[^']+': Error: /
const STATUS_PREFIX = /^(\d{3}):\s*/
const HTML_PAGE = /^\s*<(?:!doctype\s+html|html|head|body|title)[\s>]/i

/**
 * A proxy or load balancer in front of a gateway (a hosted machine waking or down) answers with its
 * own HTML error page instead of the gateway's JSON. That page is markup, not a reason a person can
 * act on, so it is shown as one short sentence with the HTTP status. Null for every other error.
 */
export function errorPageText(error: unknown): null | string {
  const raw = error instanceof Error ? error.message : typeof error === 'string' ? error : ''
  const message = raw.replace(IPC_WRAPPER, '')
  const status = STATUS_PREFIX.exec(message)
  const body = status ? message.slice(status[0].length) : message

  if (!HTML_PAGE.test(body)) {
    return null
  }

  return translateNow('notifications.errors.errorPage', status ? Number(status[1]) : null)
}

/**
 * The display message for a failed request: the one-line proxy sentence when the transport
 * answered with an HTML page, otherwise the error's own message. Never the raw markup.
 */
export function errorMessageText(error: unknown): string {
  return errorPageText(error) ?? (error instanceof Error ? error.message : String(error))
}
