import { useStore } from '@nanostores/react'

import { useI18n } from '@/i18n'
import type { DocumentAnchorLocation } from '@/lib/document-anchor'
import { FileText } from '@/lib/icons'
import { $documentSelections, removeDocumentSelection } from '@/store/document-selections'

import { visibleDocumentText } from './document-selection-send'

/**
 * This chat's document selection chips (store/document-selections.ts). Each
 * shows the file, where the selection is, and the exact bounded excerpt that
 * will be quoted, so nothing goes out the user has not seen here.
 */
export function DocumentSelectionChips({ sessionId }: { sessionId: null | string | undefined }) {
  const { t } = useI18n()
  const all = useStore($documentSelections)
  const chips = sessionId ? (all[sessionId] ?? []) : []

  if (chips.length === 0) {
    return null
  }

  return (
    <ul
      aria-label={t.desktop.documentSelectionsLabel}
      className="flex flex-wrap gap-1.5 px-3 pt-2"
      data-document-selection-chips=""
    >
      {chips.map(({ anchor, key }) => (
        <li
          className="flex max-w-full items-start gap-1.5 rounded-md border border-border bg-muted/40 px-2 py-1 text-xs"
          data-document-selection-chip={key}
          key={key}
        >
          <FileText className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
          <span className="min-w-0">
            <span className="font-medium">{visibleDocumentText(anchor.path.split(/[\\/]/).pop() ?? '')}</span>{' '}
            <span className="text-muted-foreground">{visibleDocumentText(chipWhere(anchor.location))}</span>
            <span className="line-clamp-2 break-words text-muted-foreground">
              “{visibleDocumentText(anchor.excerpt)}”
            </span>
          </span>
          <button
            aria-label={t.desktop.documentSelectionRemove}
            className="shrink-0 rounded px-1 text-muted-foreground hover:bg-muted hover:text-foreground"
            onClick={() => removeDocumentSelection(sessionId, key)}
            type="button"
          >
            ×
          </button>
        </li>
      ))}
    </ul>
  )
}

function chipWhere(location: DocumentAnchorLocation): string {
  switch (location.kind) {
    case 'block':
      return location.anchorId
    case 'range':
      return `${location.sheetName}!${location.range}`
    case 'shape':
      return `${location.anchorId} · ${location.shapeKind} ${location.shapeId}`
    case 'pdf-page':
      return `p. ${location.page}`
  }
}
