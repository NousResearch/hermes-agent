// @vitest-environment jsdom
import { beforeEach, expect, test, vi } from 'vitest'

vi.mock('@/hermes', () => ({
  getActionStatus: vi.fn(),
  installSkillFromHub: vi.fn(),
  scanSkillHub: vi.fn(),
  uninstallSkillFromHub: vi.fn(),
  updateSkillsFromHub: vi.fn()
}))
vi.mock('@/lib/query-client', () => ({ queryClient: { invalidateQueries: vi.fn() } }))
vi.mock('@/lib/slash-completion-cache', () => ({ invalidateSlashCompletions: vi.fn() }))
vi.mock('@/store/activity', () => ({ upsertDesktopActionTask: vi.fn() }))
vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: { subscribe: vi.fn(), get: () => 'default' },
  normalizeProfileKey: (v: string | null | undefined) => v || 'default'
}))

import {
  hubActionFailureDetail,
  HubInstallBlockedError,
  notifyHubActionFailed,
  parseInstallBlocked
} from './hub-actions'
import { $notifications, clearNotifications } from './notifications'

beforeEach(() => clearNotifications())

// The CLI's blocked-install tail is the only signal the Desktop gets; the toast
// must turn it into a cause and a next step — `--force` does not exist on the
// Desktop route, so it must never be the remedy shown.

// Current CLI (`hermes_cli/skills_hub.py::_scan_block_message`): "Not installed:"
// label + plain sentence; the "never installs unverified" clause marks the
// hard-block (unverified source) case.
test('the current CLI "Not installed:" tail parses into findings + trust', () => {
  const hardBlock = [
    'Scan: 3 findings. Verdict: DANGEROUS',
    "Not installed: the security scan found 3 high-risk pattern(s) in 'org/skill' (listed above). " +
      'Hermes never installs unverified skills with high-risk findings, even with --force. ' +
      'Review the findings or ask the author to fix them; to read the skill without installing, run `hermes skills inspect org/skill`.'
  ]

  expect(parseInstallBlocked(hardBlock)).toEqual({ findings: 3, unverified: true })

  // Console wrapping can split the sentence across log lines.
  const wrapped = [
    'Not installed: the security scan found 1',
    "high-risk pattern(s) in 'org/skill' (listed above). Re-run with --force to install anyway."
  ]

  expect(parseInstallBlocked(wrapped)).toEqual({ findings: 1, unverified: false })

  // No count in the sentence when the scanner reported a verdict without findings.
  const uncounted = [
    "Not installed: the security scan found high-risk patterns in 'org/skill' (listed above). Re-run with --force to install anyway."
  ]

  expect(parseInstallBlocked(uncounted)).toEqual({ findings: 0, unverified: false })

  // The real action log is Rich-wrapped at 80 columns, which can break the
  // hard-block clause between "never" and "installs" (seen on a live arxiv install).
  const wrappedHardBlock = [
    'Not installed: the security scan found 9 high-risk pattern(s) in ',
    "'NousResearch/hermes-agent/skills/research/arxiv' (listed above). Hermes never ",
    'installs unverified skills with high-risk findings, even with --force. Review '
  ]

  expect(parseInstallBlocked(wrappedHardBlock)).toEqual({ findings: 9, unverified: true })
})

test('the legacy "Installation blocked:" tail still parses and toasts a plain explanation', () => {
  const lines = [
    'Quarantined to quarantine/abc',
    'Scan: 2 findings. Verdict: CAUTION',
    'Installation blocked: Blocked (community source + caution verdict, 2 findings). Use --force to override.'
  ]

  expect(parseInstallBlocked(lines)).toEqual({ findings: 2, unverified: true })
  expect(parseInstallBlocked(['Failed to spawn skills install'])).toBeNull()

  notifyHubActionFailed(
    new HubInstallBlockedError('org/skill', 2, true, lines.join('\n')),
    'Skill action failed',
    'skill'
  )

  const toast = $notifications.get()[0]
  expect(toast?.message).not.toMatch(/--force/)
  expect(toast?.detail).toContain('Installation blocked')
})

test('a symlink path refusal uses the current run block line and routes through notifyError directly', () => {
  // Persistent action logs keep earlier runs under the same action name; a stale
  // block from an older run must not hide the latest run's actual failure.
  const lines = [
    '=== skills-install started 2026-10-13 12:00:00 run-old ===',
    'Installation blocked: Unsafe install path: old-category/old-skill (stale error)',
    '=== skills-install started 2026-10-13 12:54:18 run-new ===',
    'Scan provenance: cached; scanner skills-guard-v10; hash sha256:aebcbff6',
    'Source: official/research/searxng-search; scanned 2026-10-13T12:54:18.754184+00:00; rules: unpinned_pip_install',
    'Installation blocked: Unsafe install path: research/searxng-search (research is a symlink to ../../.agents/skills/research; refusing to install through it so a later uninstall cannot delete files outside the skills directory)'
  ]

  const detail = hubActionFailureDetail(lines)

  expect(parseInstallBlocked(lines)).toBeNull()
  expect(detail).toMatch(/^Unsafe install path: research\/searxng-search/)
  expect(detail).not.toMatch(/old-category/)
  expect(detail).not.toMatch(/unpinned_pip_install/)
  expect(detail).toContain('research is a symlink')

  const logLine = vi.fn()
  ;(window as { hermesDesktop?: { logLine?: typeof logLine } }).hermesDesktop = { logLine }

  try {
    notifyHubActionFailed(new Error(detail), 'Skill action failed', 'searxng-search')

    const toast = $notifications.get()[0]
    const shown = [toast?.title, toast?.message, toast?.detail].filter(Boolean).join('\n')

    expect(shown).toContain('Unsafe install path: research/searxng-search')
    expect(shown).toContain('research is a symlink')
    expect(shown).not.toMatch(/old-category/)
    expect(shown).not.toMatch(/unpinned_pip_install/)
    expect(toast?.action).toBeUndefined()
    expect(logLine).toHaveBeenCalledWith(expect.stringContaining('Unsafe install path: research/searxng-search'))
  } finally {
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  }
})
