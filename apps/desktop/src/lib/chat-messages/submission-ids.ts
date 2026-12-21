import type { SessionMessage } from '@/types/hermes'

import type { ChatMessage } from './types'

// One stored prompt row can answer for several sends: when the owner runs a waiting batch as one
// turn, the row keeps `display_metadata.submission_id` (the first human send's) and lists every
// batched send in `display_metadata.submission_ids`. A send landed when its id is either one.

function parsedMetadata(metadata: SessionMessage['display_metadata']): null | Record<string, unknown> {
  let parsed: unknown = metadata

  if (typeof parsed === 'string') {
    try {
      parsed = JSON.parse(parsed)
    } catch {
      return null
    }
  }

  return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null
}

const isId = (value: unknown): value is string => typeof value === 'string' && value.length > 0

/** Every send a stored row's display metadata holds: the singular id first, then the batch's. */
export function storedSubmissionIds(metadata: SessionMessage['display_metadata']): string[] {
  const parsed = parsedMetadata(metadata)
  const batch = Array.isArray(parsed?.submission_ids) ? parsed.submission_ids.filter(isId) : []

  return [...new Set([...(isId(parsed?.submission_id) ? [parsed.submission_id] : []), ...batch])]
}

/** Every send a hydrated prompt holds (`submissionId`, then a batch's `submissionIds`). */
export function heldSubmissionIds(message: Pick<ChatMessage, 'submissionId' | 'submissionIds'>): string[] {
  const ids = [...(message.submissionId ? [message.submissionId] : []), ...(message.submissionIds ?? [])]

  return ids.length > 1 ? [...new Set(ids)] : ids
}
