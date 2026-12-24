import type { ProjectCommandsCopy } from './types_project_commands'

export const enProjectCommands: ProjectCommandsCopy = {
  menu: 'Project commands',
  heading: project => `Project commands · ${project}`,
  review: 'Review project commands…',
  reviewChanged: 'Commands changed. Review them…',
  reviewTitle: 'Review project commands',
  reviewIntro: file =>
    `These commands come from ${file}. Each runs only when you pick it, in a new terminal tab on this device.`,
  reviewChangedIntro: file =>
    `${file} changed since you last trusted it. Check every command before you trust this version.`,
  trust: 'Trust these commands',
  folder: 'Folder',
  environment: 'Environment',
  platforms: 'Platforms',
  allPlatforms: 'All',
  none: 'None',
  neverRun: 'Not run in this worktree yet',
  lastPassed: when => `Last run passed · ${when}`,
  lastFailed: (code, when) => `Last run failed (exit ${code}) · ${when}`,
  skipped: count => (count === 1 ? '1 entry ignored: it breaks a rule' : `${count} entries ignored: they break a rule`),
  invalid: 'The commands file is not valid JSON with a "commands" list.',
  tooLarge: 'The commands file is too large to read.',
  missing: label => `"${label}" is no longer in the project's commands file.`,
  exited: (label, code) => `${label} exited with code ${code}. Run it again from the terminal menu.`
}
