import type { ProjectsSaveReplyResult } from '@hermes/shared'

import { $gateway } from '@/store/gateway'
import { notify, notifyError } from '@/store/notifications'
import { requestForOwnedSession } from '@/store/session-states'

export interface SaveReplyCopy {
  saveToProjectFailed: string
  savedToProject: (project: string, label: string) => string
}

/**
 * Save one assistant reply as a source of the project that owns the chat's
 * folder. `rowId` names the stored row; a live reply that has no row id yet is
 * the chat's newest reply, which the backend resolves itself. Only the reply's
 * own text is stored (never the tool calls or results around it).
 */
export async function saveReplyToProject(
  sessionId: null | string,
  rowId: number | undefined,
  copy: SaveReplyCopy
): Promise<null | ProjectsSaveReplyResult> {
  const gateway = $gateway.get()

  if (!sessionId || !gateway) {
    notifyError(new Error(!sessionId ? 'No active session' : 'Gateway not connected'), copy.saveToProjectFailed)

    return null
  }

  try {
    const result = await requestForOwnedSession<ProjectsSaveReplyResult>(
      sessionId,
      gateway.request.bind(gateway),
      'projects.save_reply',
      { session_id: sessionId, ...(rowId === undefined ? {} : { message_id: rowId }) }
    )

    notify({ kind: 'success', message: copy.savedToProject(result.project.name, result.source.label) })

    return result
  } catch (err) {
    notifyError(err, copy.saveToProjectFailed)

    return null
  }
}
