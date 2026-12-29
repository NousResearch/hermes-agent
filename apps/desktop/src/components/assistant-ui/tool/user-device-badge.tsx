import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'

const DEVICE_TOOLS = new Set(['terminal', 'read_file', 'write_file', 'patch', 'search_files', 'computer_use'])

interface DeviceCall {
  args?: unknown
  innerToolName?: string
  toolName?: string
}

/** Only Desktop tools and connector file transfers use `device` to target this computer. */
export function ranOnUserDevice({ args, innerToolName, toolName }: DeviceCall): boolean {
  const name = innerToolName || toolName

  return (
    typeof name === 'string' &&
    (DEVICE_TOOLS.has(name) || name.startsWith('connectors__')) &&
    typeof args === 'object' &&
    args !== null &&
    'device' in args &&
    args.device === 'user'
  )
}

/** "Your computer" on a tool row whose call ran on this computer through the Desktop app. */
export function UserDeviceBadge(props: DeviceCall) {
  return ranOnUserDevice(props) ? <UserDeviceMark /> : null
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
