import { useI18n } from '@/i18n'
import type { PluginCapabilityDisclosure } from '@/store/agent-plugins'

interface Props {
  disclosure?: PluginCapabilityDisclosure
  approved: string[]
  onChange: (approved: string[]) => void
  busy: boolean
}

/** Host-declared powers are opt-in, in the existing confirmation, never buried under Advanced. */
export function PluginInstallCapabilities({ disclosure, approved, onChange, busy }: Props) {
  const { t } = useI18n()
  const copy = t.skills.plugins

  if (!disclosure?.declared.length) {
    return null
  }

  return (
    <fieldset className="space-y-2" disabled={busy}>
      <legend className="font-medium">{copy.capabilitiesTitle}</legend>
      <p className="text-sm text-(--ui-text-secondary)">{copy.capabilitiesHint}</p>
      <div className="max-h-64 space-y-3 overflow-y-auto">
        {disclosure.declared.map(cap =>
          disclosure.supported.includes(cap) ? (
            <label className="flex items-start gap-2 text-sm" key={cap}>
              <input
                checked={approved.includes(cap)}
                onChange={event =>
                  onChange(event.target.checked ? [...approved, cap] : approved.filter(id => id !== cap))
                }
                type="checkbox"
              />
              <span>
                <span className="font-medium">{cap}</span>
                <span className="block text-(--ui-text-secondary)">{disclosure.descriptions[cap]}</span>
              </span>
            </label>
          ) : (
            <p className="text-sm text-(--ui-text-secondary)" key={cap}>
              {cap}: {copy.capabilityUnavailable}
            </p>
          )
        )}
      </div>
    </fieldset>
  )
}
