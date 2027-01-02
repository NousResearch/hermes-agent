import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ContextMenuItem, ContextMenuSeparator } from '@/components/ui/context-menu'
import { Tip } from '@/components/ui/tooltip'

export interface ControlAction {
  icon: string
  label: string
  run: () => void
  /** Ends the automation: red on hover, and set apart in the right-click menu. */
  destructive?: boolean
}

interface ControlActionsProps {
  actions: ControlAction[]
  disabled: boolean
}

/** A card's actions as buttons in its bar, one click each. */
export function ControlActionButtons({ actions, disabled, label }: ControlActionsProps & { label: string }) {
  return (
    <span aria-label={label} className="inline-flex items-center" role="group">
      {actions.map(action => (
        <Tip key={action.label} label={action.label}>
          <Button
            aria-label={action.label}
            className={`size-6 rounded-md text-muted-foreground/70 ${
              action.destructive ? 'hover:text-destructive' : 'hover:text-foreground/90'
            }`}
            disabled={disabled}
            onClick={action.run}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            <Codicon name={action.icon} size="0.8rem" />
          </Button>
        </Tip>
      ))}
    </span>
  )
}

/** The same actions in the card's right-click menu. */
export function ControlActionMenuItems({ actions, disabled }: ControlActionsProps) {
  return actions.map((action, index) => [
    action.destructive && index > 0 && <ContextMenuSeparator key={`${action.label}-separator`} />,
    <ContextMenuItem
      disabled={disabled}
      key={action.label}
      onSelect={action.run}
      variant={action.destructive ? 'destructive' : 'default'}
    >
      <Codicon name={action.icon} size="0.8rem" />
      <span>{action.label}</span>
    </ContextMenuItem>
  ])
}
