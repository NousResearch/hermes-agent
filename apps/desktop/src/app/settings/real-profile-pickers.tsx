import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { AlertTriangle } from '@/lib/icons'
import { cn } from '@/lib/utils'
import type { RealProfileBrowser, RealProfileCandidates } from '@/types/real-profile'

import { CONTROL_TEXT } from './constants'
import { ListRow } from './primitives'

/** Sentinel for the "follow the system / last used" rows. Empty string is what
 *  the config keys actually store, but Radix Select reserves '' for "no value",
 *  so the option value is a marker translated at the write boundary. */
const AUTO = '__auto__'

export function readStringSetting(record: Record<string, unknown> | undefined, key: string): string {
  const value = (record?.browser as Record<string, unknown> | undefined)?.[key]

  return typeof value === 'string' ? value.trim() : ''
}

/** `data` while it answers for the choice `config` holds. After a pick the previous answer stays cached until the
 *  refresh lands (or for good, when it fails), and it names the previous identity. */
export function currentCandidates(
  data: RealProfileCandidates | undefined,
  config: Record<string, unknown> | undefined
): RealProfileCandidates | undefined {
  const matches =
    data &&
    !data.superseded &&
    (data.pinned_browser ?? '') === readStringSetting(config, 'real_profile_browser').toLowerCase() &&
    (data.pinned_profile ?? '') === readStringSetting(config, 'real_profile_pin')

  return matches ? data : undefined
}

/** The identity a launch would use right now, e.g. "Brave · Personal". Falls back to the raw
 *  directory when the browser reports no display name. */
export function describeResolved(data: RealProfileCandidates | undefined): null | string {
  if (!data?.resolved_browser || !data.resolved_profile) {
    return null
  }

  const browser = data.browsers.find(row => row.key === data.resolved_browser)
  const profile = browser?.profiles.find(row => row.directory === data.resolved_profile)

  return `${browser?.label ?? data.resolved_browser} · ${profile?.name ?? data.resolved_profile}`
}

function PickerError({ children }: { children: string }) {
  return (
    <p className="mt-1.5 flex items-start gap-1 text-[length:var(--conversation-caption-font-size)] text-ds-warning">
      <AlertTriangle className="mt-0.5 size-3 shrink-0" />
      <span className="min-w-0 wrap-anywhere">{children}</span>
    </p>
  )
}

/** What is wrong with the saved choice, under the row that fixes it: once a readable browser resolves, only the
 *  profile can be wrong. The backend's text also serves the CLI and the agent, so for an unreadable browser it
 *  names the path; here the browser's name does. */
function pickerProblem(
  current: RealProfileCandidates | undefined,
  browser: RealProfileBrowser | undefined,
  noAccessHelp: (browser: string) => string
): { browser?: string; profile?: string } {
  if (!current?.error) {
    return {}
  }

  if (!current.resolved_browser) {
    return { browser: current.error }
  }

  return browser?.access_denied ? { browser: noAccessHelp(browser.label) } : { profile: current.error }
}

interface RealProfilePickersProps {
  candidates: RealProfileCandidates
  config: Record<string, unknown> | undefined
  disabled: boolean
  /** The switch is on, so the resolved identity is the one in use. */
  enabled: boolean
  onChange: (patch: Record<string, string>) => void
}

/** Which browser, and which profile in it, the agent borrows logins from. */
export function RealProfilePickers({ candidates, config, disabled, enabled, onChange }: RealProfilePickersProps) {
  const { t } = useI18n()
  const pickerCopy = t.settings.toolsets.browserRealProfile.picker
  const selectedBrowser = readStringSetting(config, 'real_profile_browser')
  const selectedPin = readStringSetting(config, 'real_profile_pin')

  const activeBrowser: RealProfileBrowser | undefined = candidates.browsers.find(
    row => row.key === (selectedBrowser.toLowerCase() || candidates.detected_default)
  )

  const detected = candidates.browsers.find(row => row.key === candidates.detected_default)
  const lastUsed = activeBrowser?.profiles.find(row => row.last_used)
  const current = currentCandidates(candidates, config)
  const resolvedLabel = describeResolved(current)

  const problem = pickerProblem(current, activeBrowser, pickerCopy.noAccessHelp)

  // A choice the backend rejects (removed profile, unknown browser) stays visible in its trigger
  // instead of reading as the default: config still says it, and the error row explains why.
  const browserIsMissing = Boolean(selectedBrowser && !candidates.browsers.some(row => row.key === selectedBrowser))
  const pinIsMissing = Boolean(selectedPin && !activeBrowser?.profiles.some(row => row.directory === selectedPin))

  return (
    <>
      <ListRow
        action={
          <Select
            disabled={disabled}
            onValueChange={value =>
              onChange(
                // A pin names a directory inside ONE browser, so it never carries over to another.
                { real_profile_browser: value === AUTO ? '' : value, real_profile_pin: '' }
              )
            }
            value={selectedBrowser || AUTO}
          >
            <SelectTrigger aria-label={pickerCopy.browserLabel} className={cn('min-w-56', CONTROL_TEXT)}>
              <SelectValue />
            </SelectTrigger>

            <SelectContent>
              <SelectItem value={AUTO}>
                {detected ? pickerCopy.systemDefaultNamed(detected.label) : pickerCopy.systemDefault}
              </SelectItem>

              {candidates.browsers.map(row => (
                // Driving one needs a profile to snapshot AND a binary to run it: say which is missing.
                <SelectItem disabled={!row.has_profile || !row.installed} key={row.key} value={row.key}>
                  {row.label}
                  {!row.installed && ` — ${pickerCopy.notInstalled}`}
                  {row.installed &&
                    !row.has_profile &&
                    ` — ${row.access_denied ? pickerCopy.noAccess : pickerCopy.noProfile}`}
                </SelectItem>
              ))}

              {browserIsMissing && <SelectItem value={selectedBrowser}>{selectedBrowser}</SelectItem>}
            </SelectContent>
          </Select>
        }
        below={problem.browser && <PickerError>{problem.browser}</PickerError>}
        description={pickerCopy.browserDescription}
        title={pickerCopy.browserLabel}
      />

      <ListRow
        action={
          <Select
            disabled={disabled || !(activeBrowser?.profiles.length || selectedPin)}
            onValueChange={value => onChange({ real_profile_pin: value === AUTO ? '' : value })}
            value={selectedPin || AUTO}
          >
            <SelectTrigger aria-label={pickerCopy.profileLabel} className={cn('min-w-56', CONTROL_TEXT)}>
              <SelectValue />
            </SelectTrigger>

            <SelectContent>
              <SelectItem value={AUTO}>
                {lastUsed ? pickerCopy.lastUsedNamed(lastUsed.name) : pickerCopy.lastUsed}
              </SelectItem>

              {activeBrowser?.profiles.map(row => (
                <SelectItem key={row.directory} value={row.directory}>
                  {row.name}
                  {row.name !== row.directory && ` (${row.directory})`}
                </SelectItem>
              ))}

              {pinIsMissing && <SelectItem value={selectedPin}>{selectedPin}</SelectItem>}
            </SelectContent>
          </Select>
        }
        below={problem.profile && <PickerError>{problem.profile}</PickerError>}
        description={pickerCopy.profileDescription}
        title={pickerCopy.profileLabel}
      />

      {enabled && !current?.error && resolvedLabel && (
        <p className="pb-3 text-[0.68rem] text-muted-foreground">{pickerCopy.browsingAs(resolvedLabel)}</p>
      )}
    </>
  )
}
