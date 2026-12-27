import type { ProfileScope, SessionInfo } from '@/hermes'
import { getAllSessionMessages } from '@/hermes'
import { translateNow } from '@/i18n'
import { notify, notifyError } from '@/store/notifications'

interface ExportSessionParams {
  sessionId: string
  profile?: ProfileScope
  title?: string | null
  session?: SessionInfo
}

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

    const json = JSON.stringify(payload, null, 2)
    const filename = sessionExportFilename(sessionId, params.title)
    const save = window.hermesDesktop?.saveTextFileAs

    if (save) {
      const result = await save({
        content: json,
        defaultPath: filename,
        filters: [{ name: 'JSON', extensions: ['json'] }],
        title: translateNow('commandCenter.exportSession')
      })

      if (!result?.saved) {
        notify({
          kind: 'info',
          message: translateNow('promptNotices.desktopCommands.saveCancelled'),
          durationMs: 2_000
        })

        return
      }
    } else {
      const blob = new Blob([json], { type: 'application/json' })
      const downloadUrl = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = downloadUrl
      anchor.download = filename
      anchor.click()
      URL.revokeObjectURL(downloadUrl)
    }

    notify({ kind: 'success', message: translateNow('desktop.sessionExported'), durationMs: 2_000 })
  } catch (err) {
    notifyError(err, translateNow('desktop.sessionExportFailed'))
  }
}
