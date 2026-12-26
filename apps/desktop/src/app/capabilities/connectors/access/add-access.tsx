import { type ReactNode, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useI18n } from '@/i18n'

import { AccessChoices } from './access-row'
import { levels, type Permissions } from './model'

interface Choice {
  key: string
  label: ReactNode
  give: (permissions: Permissions) => void
}

export function AddAccess({ label, choices, empty }: { label: string; choices: Choice[]; empty: string }) {
  const [open, setOpen] = useState(false)
  const [key, pick] = useState<string>()
  const [permissions, change] = useState<Permissions>(levels.read)
  const selected = choices.find(choice => choice.key === key)
  const { t } = useI18n()
  const copy = t.connectors.access
  return (
    <Popover
      onOpenChange={next => {
        if (next) {
          pick(undefined)
          change(levels.read)
        }
        setOpen(next)
      }}
      open={open}
    >
      <PopoverTrigger asChild>
        <button
          className="mt-2 min-h-8 text-left text-(length:--portal-type-ui-size) font-medium text-(--portal-text-brand) underline decoration-current/40 underline-offset-8 hover:decoration-current"
          type="button"
        >
          {label}
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        aria-label={label}
        className="z-(--z-modal-popover) max-h-(--radix-popover-content-available-height) w-[22rem] max-w-[calc(100vw-2rem)] space-y-3 overflow-y-auto p-3"
      >
        {choices.length === 0 ? (
          <p className="text-(length:--portal-type-ui-size)">{empty}</p>
        ) : (
          <>
            <div className="max-h-48 overflow-y-auto">
              {choices.map(choice => (
                <button
                  aria-pressed={choice.key === key}
                  className="flex min-h-9 w-full items-center gap-2 rounded-sm px-2 text-left text-(length:--portal-type-ui-size) hover:bg-(--portal-surface-row-hover) aria-pressed:bg-(--portal-surface-brand-selected)"
                  key={choice.key}
                  onClick={() => pick(choice.key)}
                  type="button"
                >
                  {choice.label}
                </button>
              ))}
            </div>
            <AccessChoices onChange={change} permissions={permissions} />
            <div className="flex items-center justify-end gap-2">
              {permissions.delete && (
                <span className="me-auto text-(length:--portal-type-meta-size) text-(--portal-text-danger)">
                  {copy.canDelete}
                </span>
              )}
              <Button
                disabled={!selected}
                onClick={() => {
                  selected?.give(permissions)
                  setOpen(false)
                }}
                size="sm"
                type="button"
              >
                {copy.give}
              </Button>
            </div>
          </>
        )}
      </PopoverContent>
    </Popover>
  )
}
