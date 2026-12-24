import type { ConnectionOperationTarget } from '@hermes/shared'
import { act, cleanup, fireEvent, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  answers,
  move,
  renderCard,
  resetCards,
  SESSION_ID,
  show
} from '@/components/assistant-ui/cards/connect-card-harness'
import { resolveTranslations } from '@/i18n'
import {
  noteChatPluginCardDeclined,
  noteChatPluginCardInstallClicked,
  noteChatPluginCardOffered
} from '@/store/chat-plugin-card-metrics'
import { $desktopMetricsGate } from '@/store/desktop-metrics'
import { $profiles } from '@/store/profile'

vi.mock('@/store/chat-plugin-card-metrics', () => ({
  noteChatPluginCardDeclined: vi.fn(),
  noteChatPluginCardInstallClicked: vi.fn(),
  noteChatPluginCardOffered: vi.fn()
}))

// The wording the active shell renders (the redesign by default).
const en = resolveTranslations('en')

const SHA = '5023f3a4ea5023f3a4ea5023f3a4ea5023f3a4ea'

const NVIDIA_APP: ConnectionOperationTarget = {
  action: 'install',
  description: 'Read driver and overlay state, optimise games, capture the overlay.',
  display: 'NVIDIA App',
  has_desktop_half: false,
  kind: 'plugin',
  name: 'nvidia-app',
  platforms: ['windows'],
  repo: 'https://github.com/NousResearch/hermes-nvidia',
  sha: SHA,
  state: 'pending',
  subdir: 'nvidia-app',
  target_profile: 'default',
  tier: 'official'
}

const OBSIDIAN: ConnectionOperationTarget = {
  action: 'install',
  description: 'Read, search and write notes in your vault.',
  display: 'Obsidian notes',
  kind: 'skill',
  name: 'obsidian-notes',
  state: 'pending',
  target_profile: 'default',
  tier: 'community'
}

function openCard(targets: ConnectionOperationTarget[] = [NVIDIA_APP, OBSIDIAN]) {
  show({ targets })

  return renderCard(card => <div data-testid="catalog">{card}</div>)
}

const pushFrame = (targets: ConnectionOperationTarget[], seq: number) => move({ seq, targets })

const row = (name: string) => {
  const node = screen.getByTestId('catalog').querySelector<HTMLElement>(`[data-connector-row="${name}"]`)

  if (!node) {
    throw new Error(`no row ${name}`)
  }

  return within(node)
}

beforeEach(() => {
  // Radix Select scrolls the chosen option into view; jsdom has no layout.
  Object.defineProperty(Element.prototype, 'scrollIntoView', {
    configurable: true,
    value: vi.fn()
  })
  $desktopMetricsGate.set(null)
  vi.mocked(noteChatPluginCardDeclined).mockClear()
  vi.mocked(noteChatPluginCardInstallClicked).mockClear()
  vi.mocked(noteChatPluginCardOffered).mockClear()
  $profiles.set([
    {
      has_env: false,
      is_default: true,
      model: null,
      name: 'default',
      path: '/p/default',
      provider: null,
      skill_count: 0
    },
    { has_env: false, is_default: false, model: null, name: 'work', path: '/p/work', provider: null, skill_count: 0 }
  ])
})

afterEach(() => {
  cleanup()
  resetCards()
  $desktopMetricsGate.set(null)
  vi.clearAllMocks()
})

describe('the catalog install card', () => {
  it('draws plugin and skill rows as catalog items with their purpose, and a platform only when restricted', () => {
    openCard()

    expect(screen.getByTestId('catalog').querySelectorAll('[data-connector-row]')).toHaveLength(2)
    expect(row('nvidia-app').getByText('Plugin')).toBeTruthy()
    expect(row('nvidia-app').getByText(NVIDIA_APP.description!)).toBeTruthy()
    expect(row('nvidia-app').getByText('Windows')).toBeTruthy()
    expect(row('obsidian-notes').getByText('Skill')).toBeTruthy()
    expect(row('obsidian-notes').getByText(OBSIDIAN.description!)).toBeTruthy()
    expect(row('obsidian-notes').queryByText('Windows')).toBeNull()
  })

  it('says Installed only after the backend confirms', () => {
    openCard()
    expect(row('nvidia-app').queryByText('Installed')).toBeNull()

    pushFrame([{ ...NVIDIA_APP, resolved: true, state: 'connected' }, OBSIDIAN], 2)

    expect(row('nvidia-app').getByRole('status').textContent).toContain('Installed')
    expect(row('obsidian-notes').queryByText('Installed')).toBeNull()
  })

  it('says Not now until a row resolves, then Skip remaining, and keeps the installed row', async () => {
    openCard()
    expect(screen.getByRole('button', { name: en.connectors.skip })).toBeTruthy()

    pushFrame(
      [
        { ...NVIDIA_APP, resolved: true, state: 'connected' },
        { ...OBSIDIAN, resolved: false, state: 'pending' }
      ],
      2
    )

    const skip = await screen.findByRole('button', { name: en.connectors.skipRemaining })
    fireEvent.click(skip)

    expect(answers.mock.calls).toEqual([[{ action: 'skip_rest', rev: 2, values: {} }]])
    expect(row('nvidia-app').getByText(/Installed/)).toBeTruthy()
  })

  it('sends defaults from the row, the modal values from Advanced, and nothing on Cancel', async () => {
    openCard()

    fireEvent.click(row('obsidian-notes').getByRole('button', { name: 'Install' }))
    expect(answers).toHaveBeenLastCalledWith({
      action: 'run:obsidian-notes',
      rev: 1,
      values: {}
    })
    pushFrame([NVIDIA_APP, { ...OBSIDIAN, state: 'initiated' }], 2)

    fireEvent.click(row('nvidia-app').getByRole('button', { name: 'Advanced' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(answers).toHaveBeenCalledTimes(1)

    fireEvent.click(row('nvidia-app').getByRole('button', { name: 'Advanced' }))
    const dialog = within(screen.getByRole('dialog'))
    fireEvent.click(dialog.getByRole('combobox', { name: en.settings.plugins.installModal.profileLabel }))
    fireEvent.click(await screen.findByRole('option', { name: 'work' }))
    fireEvent.click(dialog.getByRole('switch', { name: /Force reinstall/ }))
    fireEvent.click(dialog.getByRole('button', { name: 'Install' }))

    expect(answers).toHaveBeenLastCalledWith({
      action: 'run:nvidia-app',
      rev: 2,
      values: {
        'agent_half:nvidia-app': true,
        'enable:nvidia-app': true,
        'force:nvidia-app': true,
        'ref:nvidia-app': SHA,
        'target_profile:nvidia-app': 'work'
      }
    })
  })

  it('settles each row to its outcome and retries only the failed one', async () => {
    const tools = Array.from({ length: 12 }, (_, index) => `nvapp_client_tool_${index}`)

    openCard([NVIDIA_APP, { ...NVIDIA_APP, display: 'NVIDIA Broadcast', name: 'nvidia-broadcast' }, OBSIDIAN])
    pushFrame(
      [
        { ...NVIDIA_APP, state: 'connected', tools },
        {
          ...NVIDIA_APP,
          detail: 'NVIDIA Broadcast is not running',
          display: 'NVIDIA Broadcast',
          name: 'nvidia-broadcast',
          state: 'failed'
        },
        { ...OBSIDIAN, state: 'skipped' }
      ],
      2
    )

    expect(row('nvidia-app').getByText(/Installed · 12 tools/)).toBeTruthy()
    expect(row('nvidia-app').queryByText('nvapp_client_tool_0')).toBeNull()
    fireEvent.click(row('nvidia-app').getByRole('button', { name: 'show names' }))
    expect(row('nvidia-app').getByText('nvapp_client_tool_0')).toBeTruthy()
    expect(row('nvidia-broadcast').getByText(/NVIDIA Broadcast is not running/)).toBeTruthy()
    expect(row('obsidian-notes').getByText('Skipped')).toBeTruthy()
    expect(row('obsidian-notes').queryByRole('button')).toBeNull()

    fireEvent.click(row('nvidia-broadcast').getByRole('button', { name: 'Try again' }))
    expect(answers.mock.calls).toEqual([[{ action: 'run:nvidia-broadcast', rev: 2, values: {} }]])
  })

  it('hides the redundant per-row Skip button on a single-item card while keeping footer Not now', () => {
    openCard([NVIDIA_APP])

    expect(row('nvidia-app').getByRole('button', { name: 'Install' })).toBeTruthy()
    expect(row('nvidia-app').queryByRole('button', { name: 'Skip' })).toBeNull()
    expect(screen.getByRole('button', { name: en.connectors.skip })).toBeTruthy()
  })
})

describe('the catalog install card’s plugin counters', () => {
  it('reports a plugin card as offered, and re-checks when the consent gate resolves while mounted', () => {
    openCard()
    expect(noteChatPluginCardOffered).toHaveBeenCalledWith(SESSION_ID)
    const offeredSoFar = vi.mocked(noteChatPluginCardOffered).mock.calls.length

    act(() => $desktopMetricsGate.set('on'))

    expect(vi.mocked(noteChatPluginCardOffered).mock.calls.length).toBeGreaterThan(offeredSoFar)
  })

  it('reports Install pressed on a plugin row', () => {
    openCard()
    fireEvent.click(row('nvidia-app').getByRole('button', { name: 'Install' }))
    expect(noteChatPluginCardInstallClicked).toHaveBeenCalledWith(SESSION_ID)
  })

  it('reports Install pressed from Advanced on a plugin row', async () => {
    openCard()
    fireEvent.click(row('nvidia-app').getByRole('button', { name: 'Advanced' }))
    const dialog = within(await screen.findByRole('dialog'))
    fireEvent.click(dialog.getByRole('button', { name: 'Install' }))
    expect(noteChatPluginCardInstallClicked).toHaveBeenCalledWith(SESSION_ID)
  })

  it('reports Not now as a decline', () => {
    openCard()
    fireEvent.click(screen.getByRole('button', { name: en.connectors.skip }))
    expect(noteChatPluginCardDeclined).toHaveBeenCalledWith(SESSION_ID)
  })

  it('does not report a skill-only card as a plugin offer, Install or decline', () => {
    openCard([OBSIDIAN])
    expect(noteChatPluginCardOffered).not.toHaveBeenCalled()

    fireEvent.click(row('obsidian-notes').getByRole('button', { name: 'Install' }))
    expect(noteChatPluginCardInstallClicked).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: en.connectors.skip }))
    expect(noteChatPluginCardDeclined).not.toHaveBeenCalled()
  })
})
