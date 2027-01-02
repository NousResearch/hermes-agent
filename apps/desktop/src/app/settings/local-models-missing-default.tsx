import type { ReactElement } from 'react'

import { useI18n } from '@/i18n'
import { AlertTriangle, Info } from '@/lib/icons'
import { cn } from '@/lib/utils'
import type { LocalModelsStatus } from '@/types/hermes'

interface LocalModelsMissingDefaultProps {
  status: LocalModelsStatus
}

/** The default model has no file here (deleted here, by another agent or outside Hermes), so it has no
 *  row left to carry the Default pill and nothing else on this page says what new chats do. A warning
 *  when they fail; a neutral note when a detected llama-server answers them, which can be intended. */
export function LocalModelsMissingDefault({ status }: LocalModelsMissingDefaultProps): null | ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels
  const { active_model_detected_url: server, active_model_id: model, active_model_missing: missing } = status

  if (!model || (!missing && !server)) {
    return null
  }

  const Icon = missing ? AlertTriangle : Info

  return (
    <div
      className={cn(
        'mb-5 flex items-start gap-2 rounded-md border px-3 py-2.5 text-sm',
        missing
          ? 'border-ds-warning/60 bg-ds-warning/15 text-ds-warning'
          : 'border-(--ui-stroke-secondary) bg-(--ui-bg-tertiary) text-(--ui-text-primary)'
      )}
      role="status"
    >
      <Icon className="mt-0.5 size-4 shrink-0" />
      <div className="min-w-0 wrap-anywhere">
        <p className="font-medium">{missing ? copy.missingDefaultTitle : copy.detectedServerTitle}</p>
        <p>{missing || !server ? copy.missingDefaultDetail(model) : copy.detectedServerDetail(model, server)}</p>
      </div>
    </div>
  )
}
