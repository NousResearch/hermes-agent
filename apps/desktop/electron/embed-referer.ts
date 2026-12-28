import { session } from 'electron'

import { allowOnlyPermissions, installSessionPermissionPolicy } from './session-permission-policy'

const EMBED_SESSION_PARTITION = 'persist:hermes-embed'
const EMBED_REFERER = 'https://www.youtube.com/'

const YOUTUBE_REFERER_HOST_RE =
  /(^|\.)(youtube\.com|youtube-nocookie\.com|googlevideo\.com|ytimg\.com|youtubei\.googleapis\.com)$/i

function installEmbedRefererForSession(embedSession) {
  if (!embedSession) {
    return
  }

  embedSession.webRequest.onBeforeSendHeaders((details, callback) => {
    let host = ''

    try {
      host = new URL(details.url).hostname
    } catch {
      host = ''
    }

    if (!YOUTUBE_REFERER_HOST_RE.test(host)) {
      callback({ requestHeaders: details.requestHeaders })

      return
    }

    const headers = { ...details.requestHeaders }

    if (!headers.Referer && !headers.referer) {
      headers.Referer = EMBED_REFERER
    }

    callback({ requestHeaders: headers })
  })
}

/**
 * Stamp Referer on YouTube requests in the embed webview partition only, and
 * give its pages fullscreen (the player button) and no other permission.
 */
function installEmbedReferer() {
  try {
    const embedSession = session.fromPartition(EMBED_SESSION_PARTITION)
    installSessionPermissionPolicy(embedSession, allowOnlyPermissions(['fullscreen', 'automatic-fullscreen']))
    installEmbedRefererForSession(embedSession)
  } catch {
    // Non-fatal: embeds still render; YouTube may show referer errors.
  }
}

export { installEmbedReferer }
