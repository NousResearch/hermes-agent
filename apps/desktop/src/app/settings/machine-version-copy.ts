import { type BundledLocale, type Locale, type Translations, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

/** Copy for each machine's Hermes version (Settings ▸ Machines rows, About & Updates, the updates
 *  window and Update all). Redesign-only: "machine" is the redesign's noun for a Hermes backend. */
export interface MachineVersionCopy {
  version: (version: string) => string
  checking: string
  unknown: string
  upToDate: string
  updateAvailable: string
  /** The badge when both ends are known: "Update available (v1.0.2 → v1.0.3)". */
  updateAvailableMove: (from: string, to: string) => string
  cloudManaged: string
  update: string
  updating: string
  confirmTitle: (machine: string) => string
  confirmDesc: string
  started: string
  failed: string
  /** The updates window and the rail, naming the machine an update waits on. */
  machineAvailable: (machine: string) => string
  machineAvailableBody: (from: string, to: string) => string
  /** The rail's update row when updates wait on several machines. */
  machinesAvailable: (count: number) => string
  machinesTitle: string
  /** The tag on the machine this window is on (the list never moves it). */
  thisWindow: string
  /** The list's one button that updates every machine that is out of date. */
  updateAll: string
  updateAllTitle: string
  /** Update all's confirm button, counting the machines it updates. */
  updateAllConfirm: (count: number) => string
  updateAllDesc: string
  updateAllNothing: string
  /** Update all lists a machine it could not check, and leaves it alone. */
  updateAllUnknown: string
}

const en: MachineVersionCopy = {
  version: version => `v${version}`,
  checking: 'Checking version…',
  unknown: 'Version unknown',
  upToDate: 'Up to date',
  updateAvailable: 'Update available',
  updateAvailableMove: (from, to) => `Update available (v${from} → v${to})`,
  cloudManaged: 'Updated by Hermes Cloud',
  update: 'Update',
  updating: 'Updating…',
  confirmTitle: machine => `Update ${machine}?`,
  confirmDesc: 'Hermes updates and restarts on this machine. Chats running on it stop until it is back.',
  started: 'Update started',
  failed: 'Couldn’t update this machine',
  machineAvailable: machine => `${machine}: update available`,
  machineAvailableBody: (from, to) => `Currently on v${from}. Updating installs v${to}.`,
  machinesAvailable: count => `Updates for ${count} machines`,
  machinesTitle: 'Machines',
  thisWindow: 'This window',
  updateAll: 'Update all',
  updateAllTitle: 'Update the machines that are out of date?',
  updateAllConfirm: count => (count === 1 ? 'Update 1 machine' : `Update ${count} machines`),
  updateAllDesc:
    'Hermes updates and restarts the machines that are out of date. Chats running on them stop until they are back.',
  updateAllNothing: 'Every machine is up to date.',
  updateAllUnknown: 'Couldn’t check, so it is left as is'
}
async function loadMachineVersionCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<MachineVersionCopy> {
  const mod = await import('./machine-version-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const machineVersionCopy = redesignCopyLazy('machineVersions', en, loadMachineVersionCopyLocale)

export function useMachineVersionCopy(): MachineVersionCopy {
  return machineVersionCopy(useI18n().locale)
}

/** The words a bulk update's plan and its toasts use. The redesign says "machine"; the classic
 *  shell keeps its own catalog's "instance" wording, so its Update all is just as informed. */
export type MachinePlanCopy = Pick<
  MachineVersionCopy,
  'cloudManaged' | 'updateAllNothing' | 'updateAllUnknown' | 'updateAvailable' | 'upToDate' | 'version'
>

export function machinePlanCopy(
  locale: Locale,
  redesign: boolean,
  s: Translations['settings']['connections']
): MachinePlanCopy {
  if (redesign) {
    return machineVersionCopy(locale)
  }

  return {
    cloudManaged: s.updateSkippedCloud,
    updateAllNothing: s.updateAllNothing,
    updateAllUnknown: s.updateAllUnknown,
    updateAvailable: s.updateAvailableShort,
    upToDate: s.updateUpToDate,
    version: version => `v${version}`
  }
}
