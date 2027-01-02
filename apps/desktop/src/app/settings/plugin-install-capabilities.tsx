import { useI18n } from '@/i18n'
import type { PluginCapabilityDisclosure } from '@/store/agent-plugins'

interface Props {
  disclosure?: PluginCapabilityDisclosure
}

/** Install grants every listed capability; Cancel leaves the plugin uninstalled. */
export function PluginInstallCapabilities({ disclosure }: Props) {
  const { t } = useI18n()

  if (!disclosure?.declared.length) {
    return null
  }

  return (
    <section className="space-y-2">
      <h3 className="font-medium">{t.skills.plugins.capabilitiesTitle}</h3>
      <ul className="max-h-64 space-y-3 overflow-y-auto">
        {disclosure.declared.map(cap => (
          <li className="text-sm" key={cap}>
            <span className="font-medium">{cap}</span>
            <span className="block text-(--ui-text-secondary)">{disclosure.descriptions[cap]}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}
