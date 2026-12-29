import { Button } from '@/components/ui/button'

import type { LightRipgrepAction } from '../../../electron/user-device/bridge-types'
import { ListRow } from '../settings/primitives'

/** What a download's status says, and the button that moves it on. */
export type LightDownloadStep = [message: string, label?: string, action?: LightRipgrepAction]

interface LightDownloadRowProps {
  description: null | string
  failed: boolean
  onAction: (action: LightRipgrepAction) => void
  step: LightDownloadStep
  title: string
}

export function LightDownloadRow({ description, failed, onAction, step, title }: LightDownloadRowProps) {
  const [message, label, action] = step
  return (
    <ListRow
      action={
        action && (
          <Button onClick={() => onAction(action)} size="sm" variant="secondary">
            {label}
          </Button>
        )
      }
      below={
        message && (
          <div
            className="mt-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-secondary)"
            role={failed ? 'alert' : 'status'}
          >
            {message}
          </div>
        )
      }
      description={description}
      title={title}
    />
  )
}
