import type { SessionInfo } from '@/types/hermes'

import { reloadPersistedDrafts, requestComposerDraftSync, takeSessionDraft } from './composer'

export function hasUnsentSettlementDraft(row: SessionInfo): boolean {
  reloadPersistedDrafts()
  requestComposerDraftSync('flush')
  const aliases = new Set([row.id, row._lineage_root_id, ...(row._lineage_ids ?? [])].filter(Boolean) as string[])
  for (const id of aliases) {
    requestComposerDraftSync('flush', `tile:${id}`)
  }
  return [...aliases].some(id => {
    const draft = takeSessionDraft(id)
    return Boolean(draft.text.trim() || draft.attachments.length)
  })
}
