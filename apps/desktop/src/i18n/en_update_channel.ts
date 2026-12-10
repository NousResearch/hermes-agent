import type { UpdateChannelCopy } from './types_update_channel'

export const enUpdateChannel: UpdateChannelCopy = {
  title: 'Update channel',
  backendTitle: 'Backend update channel',
  description:
    'Stable installs published releases only. Canary tracks nightly preview builds. Every commit follows the main branch as changes land.',
  stable: 'Stable releases',
  main: 'Every commit',
  stableConfirmTitle: 'Switch to stable releases?',
  stableConfirmBody:
    'Hermes will move to the latest published release, which can be older than the code you run now. Data written by newer code may not read correctly, so back it up first.',
  stableConfirm: 'Switch to stable',
  failed: 'Could not change the update channel',
  detailsLabel: 'Channel',
  branch: (b: string) => `Branch: ${b}`,
  change: 'Change',
  latestRelease: (v: string) => `You’re on the latest stable release (${v}).`,
  rollbackTitle: (v: string) => `Back to stable release ${v}`,
  rollbackBody: (v: string) =>
    `This build is newer than the stable release ${v}. Installing it moves Hermes back to that release.`,
  heldBody: (v: string) =>
    `This build is newer than stable release ${v}. Your sessions already use a gateway runtime that ${v} cannot open, so Hermes stays on this build until a newer stable release ships.`,
  rollbackAction: (v: string) => `Roll back to ${v}`,
  allChanges: 'See all changes',
  packagedStableDescription:
    'This package follows Stable releases. Install Canary side by side to try nightly preview builds without replacing this app.',
  packagedStoreDescription:
    'Microsoft Store manages updates for this Stable build. Canary is a separate side-by-side install for trying nightly preview builds.',
  packagedCanaryDescription:
    'This package follows nightly Canary preview builds. Install Stable side by side if you also want published releases.',
  packagedChannelDescription: (c: string) =>
    `This package is built for the ${c} channel. Install Stable side by side if you also want published releases.`,
  aboutCanary: 'About Canary',
  downloadCanary: 'Download Canary',
  downloadStable: 'Download Stable'
}
