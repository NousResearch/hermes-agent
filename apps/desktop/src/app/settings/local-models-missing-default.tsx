import type { ReactElement } from 'react'

import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'

interface LocalModelsMissingDefaultProps {
  model: string
}

/** The default model's file is gone (deleted here, by another agent or outside Hermes). It has no row
 *  left to carry the Default pill, so nothing else on this page says why new chats fail. */
export function LocalModelsMissingDefault({ model }: LocalModelsMissingDefaultProps): ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels

  return (
    <div
      className="mb-5 flex items-start gap-2 rounded-md border border-ds-warning/60 bg-ds-warning/15 px-3 py-2.5 text-sm text-ds-warning"
      role="status"
    >
      <AlertTriangle className="mt-0.5 size-4 shrink-0" />
      <div className="min-w-0 wrap-anywhere">
        <p className="font-medium">{copy.missingDefaultTitle}</p>
        <p>{copy.missingDefaultDetail(model)}</p>
      </div>
    </div>
  )
}
