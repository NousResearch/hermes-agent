import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'

/** The tool call targeted the user's own computer (`device: "user"`), not the agent's machine. */
export function ranOnUserDevice(args: unknown): boolean {
  return typeof args === 'object' && args !== null && (args as { device?: unknown }).device === 'user'
}

/** "Your computer" on a tool row whose call ran on this computer through the Desktop app. */
export function UserDeviceBadge({ args }: { args: unknown }) {
  return ranOnUserDevice(args) ? <UserDeviceMark /> : null
}

/** The badge itself; a collapsed run of calls shows it when any call in it acted on this computer. */
export function UserDeviceMark() {
  const { t } = useI18n()
  const copy = t.assistant.approval.device

  return (
    <Tip label={copy.badgeHint}>
      <span
        className="shrink-0 rounded-full border border-(--ui-stroke-secondary) px-1.5 text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] leading-4 text-(--ui-text-secondary)"
        data-slot="tool-device-badge"
      >
        {copy.badge}
      </span>
    </Tip>
  )
}
