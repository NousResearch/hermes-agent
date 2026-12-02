import { useI18n } from '@/i18n'
import type { PluginCapabilityDisclosure } from '@/store/agent-plugins'

import type { ProbeResult } from './plugin-install-run'

interface CapabilityChoice {
  probe: null | ProbeResult
  approved: string[]
}

/** A new accepted inspection starts fresh; user choices belong only to the inspection on screen. */
export function approvedPluginCapabilities(probe: null | ProbeResult, choice: null | CapabilityChoice): string[] {
  if (choice?.probe === probe) {
    return choice.approved
  }

  const disclosure = probe?.ok ? probe.capabilities : undefined

  return disclosure?.declared.filter(cap => disclosure.supported.includes(cap)) ?? []
}

interface Props {
  disclosure?: PluginCapabilityDisclosure
  approved: string[]
  onChange: (approved: string[]) => void
  busy: boolean
}

/** Install consents to the checked powers; unsupported declarations remain unavailable. */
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
