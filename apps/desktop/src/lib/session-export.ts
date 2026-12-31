import type { ProfileScope, SessionInfo } from '@/hermes'
import { getAllSessionMessages } from '@/hermes'
import { translateNow } from '@/i18n'
import { downloadBlob } from '@/lib/download'
import { notify, notifyError } from '@/store/notifications'

interface ExportSessionParams {
  sessionId: string
  profile?: ProfileScope
  title?: string | null
  session?: SessionInfo
}

const EXPORT_SAVE_FILTERS = [{ extensions: ['json'], name: 'JSON' }]

/** `hermes:saveTextFileAs` refuses text above this size (electron/save-text-file.ts). */
const SAVE_TEXT_MAX_BYTES = 64 * 1024 * 1024

function sanitizeFilenamePart(value: string) {
  return value
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48)
}

function sessionExportFilename(sessionId: string, title?: string | null) {
  const titlePart = title ? sanitizeFilenamePart(title) : ''
  const idPart = sanitizeFilenamePart(sessionId).slice(0, 8) || 'session'

  return `${titlePart || 'session'}-${idPart}.json`
}

const announceExported = () =>
  notify({ kind: 'success', message: translateNow('desktop.sessionExported'), durationMs: 2_000 })

export async function exportSession(sessionId: string, params: Omit<ExportSessionParams, 'sessionId'> = {}) {
  if (!sessionId) {
    return
  }

  try {
    const profile = params.profile ?? params.session?.profile
    const { messages } = await getAllSessionMessages(sessionId, profile)

    const payload = {
      exported_at: new Date().toISOString(),
      session_id: sessionId,
      title: params.title ?? null,
      session: params.session ?? null,
      message_count: messages.length,
      messages
    }

    const content = JSON.stringify(payload, null, 2)
    const filename = sessionExportFilename(sessionId, params.title)
    const save = window.hermesDesktop?.saveTextFileAs

    // Desktop: the native dialog reports whether the file was written, so a
    // cancelled save stays silent instead of claiming an export that never was.
    if (save) {
      // A multibyte transcript can pass the message-size cap yet exceed the
      // writer's byte cap; pay for a Blob only when UTF-8 could be that big.
      if (content.length > SAVE_TEXT_MAX_BYTES / 3) {
        const blob = new Blob([content], { type: 'application/json' })

        if (blob.size > SAVE_TEXT_MAX_BYTES) {
          downloadBlob(blob, filename)
          return
        }
      }

      const result = await save({ content, defaultPath: filename, filters: EXPORT_SAVE_FILTERS })

      if (result?.saved) {
        announceExported()
      }

      return
    }

    // Browser: the page cannot observe a download once the anchor is clicked.
    downloadBlob(new Blob([content], { type: 'application/json' }), filename)
    announceExported()
  } catch (err) {
    notifyError(err, translateNow('desktop.sessionExportFailed'), { durationMs: 0 })
  }
}
