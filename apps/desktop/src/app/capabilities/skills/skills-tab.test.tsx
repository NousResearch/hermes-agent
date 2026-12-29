// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { type RefObject, useEffect, useRef } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { CodeEditorApi } from '@/components/chat/code-editor'
import type * as HermesApi from '@/hermes'
import { TRANSLATIONS } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import type * as HubActions from '@/store/hub-actions'
import { $paneHeightOverride, setPaneHeightOverride } from '@/store/panes'
import type { SkillInfo } from '@/types/hermes'

import { $catalogCardView } from '../catalog/store'

import { skillsQueryKey } from './skills-data'

const getSkills = vi.fn()
const getToolsets = vi.fn()
const getProfiles = vi.fn()
const getOfficialSkills = vi.fn()
const getSkillContent = vi.fn()
const setSkillLocked = vi.fn()
const setSkillEnabled = vi.fn()
const getLearningNode = vi.fn()
const editLearningNode = vi.fn()
const saveSkillFile = vi.fn()
const getHermesConfigRecord = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  editLearningNode: (id: string, content: string, profile?: unknown) => editLearningNode(id, content, profile),
  getHermesConfigRecord: (profile?: unknown) => getHermesConfigRecord(profile),
  getLearningNode: (id: string, profile?: unknown) => getLearningNode(id, profile),
  getOfficialSkills: (profile?: unknown) => getOfficialSkills(profile),
  getProfiles: () => getProfiles(),
  getSkillContent: (name: string, profile?: unknown, file?: string) => getSkillContent(name, profile, file),
  getSkills: (profile?: unknown) => getSkills(profile),
  getToolsets: (profile?: unknown) => getToolsets(profile),
  saveSkillFile: (name: string, file: string, content: string, profile?: unknown) =>
    saveSkillFile(name, file, content, profile),
  setSkillEnabled: (name: string, enabled: boolean, profile?: unknown) => setSkillEnabled(name, enabled, profile),
  setSkillLocked: (name: string, locked: boolean, profile?: unknown) => setSkillLocked(name, locked, profile)
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/store/hub-actions', async importOriginal => ({
  ...(await importOriginal<typeof HubActions>()),
  installHubSkill: vi.fn().mockResolvedValue(undefined)
}))

// Mirror real CodeEditor's focus-on-mount, Escape/Mod-S, and apiRef.focus() behavior in jsdom.
vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({
    apiRef,
    disabled,
    initialValue,
    onCancel,
    onChange,
    onSave
  }: {
    apiRef?: RefObject<CodeEditorApi | null>
    disabled?: boolean
    initialValue: string
    onCancel?: () => void
    onChange: (value: string) => void
    onSave?: () => void
  }) => {
    const textareaRef = useRef<HTMLTextAreaElement | null>(null)

    useEffect(() => {
      textareaRef.current?.focus()
    }, [])

    const bindTextarea = (node: HTMLTextAreaElement | null) => {
      textareaRef.current = node

      if (apiRef) {
        apiRef.current = node
          ? {
              focus: () => node.focus(),
              formatJson: () => ({ ok: true }),
              setCursor: () => node.focus()
            }
          : null
      }
    }

    return (
      <textarea
        aria-label="SKILL.md editor"
        defaultValue={initialValue}
        disabled={disabled}
        onChange={event => onChange(event.target.value)}
        onKeyDown={event => {
          if (event.key === 'Escape') {
            onCancel?.()
          } else if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 's') {
            event.preventDefault()
            onSave?.()
          }
        }}
        ref={bindTextarea}
      />
    )
  }
}))

const { CapabilitiesView } = await import('../index')
const { $shellChoice } = await import('@/store/shell-variant')

const LONG_BODY_LINES = Array.from({ length: 245 }, (_, index) => `- Checklist step ${index + 1}: verify path ${index + 1}.`).join('\n')
const LONG_SKILL_MD = `---\nname: path-simulation\ndescription: Walk every workflow path before shipping.\ncategory: workflow\n---\n\n# Path Simulation Checklist\n\n${LONG_BODY_LINES}\n`

const LOCKED_LOCAL_SKILL: SkillInfo = {
  category: 'workflow',
  description: 'Walk every workflow path before shipping.',
  enabled: true,
  locked: true,
  name: 'path-simulation',
  provenance: 'agent',
  usage: 363
}

const BUNDLED_SKILL: SkillInfo = {
  category: 'research',
  description: 'Search arXiv papers.',
  enabled: true,
  locked: false,
  name: 'arxiv',
  provenance: 'bundled',
  usage: 4
}

async function renderMarketSkills(props: Partial<Parameters<typeof CapabilitiesView>[0]> = {}) {
  let result!: ReturnType<typeof render>

  await act(async () => {
    result = render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={['/capabilities?tab=skills']}>
          <CapabilitiesView surface="capabilities" {...props} />
        </MemoryRouter>
      </QueryClientProvider>
    )
  })

  return result
}

beforeEach(() => {
  $shellChoice.set(true)
  $catalogCardView.set(true)
  setPaneHeightOverride('skill-editor', undefined)
  Element.prototype.scrollIntoView = vi.fn()
  getSkills.mockResolvedValue([LOCKED_LOCAL_SKILL, BUNDLED_SKILL])
  getToolsets.mockResolvedValue([])
  getProfiles.mockResolvedValue({ profiles: [{ is_default: true, name: 'default' }] })
  getOfficialSkills.mockResolvedValue({ skills: [] })
  getHermesConfigRecord.mockResolvedValue({})
  getSkillContent.mockImplementation(async (name: string) => ({
    content: name === 'path-simulation' ? LONG_SKILL_MD : `---\nname: ${name}\n---\n\n# ${name}\n`,
    name,
    path: `/skills/${name}/SKILL.md`
  }))
  getLearningNode.mockResolvedValue({
    content: LONG_SKILL_MD,
    kind: 'skill',
    label: 'path-simulation',
    ok: true
  })
  editLearningNode.mockResolvedValue({ message: 'updated', ok: true })
  setSkillLocked.mockImplementation(async (name: string, locked: boolean) => ({ locked, name, ok: true }))
  setSkillEnabled.mockImplementation(async (name: string, enabled: boolean) => ({ enabled, name, ok: true }))
  queryClient.setQueryData(['public-catalog', 'skills'], [])
  queryClient.setQueryData(['public-catalog', 'plugins'], [])
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $catalogCardView.set(true)
  setPaneHeightOverride('skill-editor', undefined)
  vi.clearAllMocks()
  queryClient.clear()
})

describe('HADESK-420: Hermes Market skill detail lock toggle and Edit visibility', { timeout: 60_000 }, () => {
  it('offers a real lock/unlock toggle in Hermes Market without an inert header lock glyph', async () => {
    await renderMarketSkills()

    const card = (await screen.findByRole('button', { name: 'path-simulation' })).closest('article')!
    // Cards keep the status indicator while the skill is locked.
    expect(card.querySelector('[data-slot="skill-locked-indicator"]')).not.toBeNull()
    // Per-agent enablement switch stays off Market ($capabilitiesManagedPerAgent intact).
    expect(screen.queryByRole('switch', { name: 'path-simulation' })).toBeNull()

    fireEvent.click(within(card).getByRole('button', { name: 'path-simulation' }))

    const dialog = await screen.findByRole('dialog', { name: 'path-simulation' })
    await within(dialog).findByText('Path Simulation Checklist')

    // No inert lock glyph masquerading as a button next to the dialog close X.
    expect(dialog.querySelector('[data-slot="skill-locked-indicator"]')).toBeNull()

    // Real interactive lock toggle + hint are rendered inside the dialog.
    const lockToggle = within(dialog).getByRole('button', { name: TRANSLATIONS.en.skills.locked })
    expect(lockToggle.getAttribute('data-slot')).toBe('skill-lock-toggle')
    expect(lockToggle.getAttribute('aria-pressed')).toBe('true')
    expect(within(dialog).getByText(TRANSLATIONS.en.skills.lockHint)).toBeTruthy()

    // Unlock updates backend, button state, hint, and underlying card indicator.
    getSkills.mockResolvedValue([{ ...LOCKED_LOCAL_SKILL, locked: false }, BUNDLED_SKILL])
    fireEvent.click(lockToggle)

    await waitFor(() => expect(setSkillLocked).toHaveBeenCalledWith('path-simulation', false, 'default'))
    await waitFor(() =>
      expect(within(dialog).getByRole('button', { name: TRANSLATIONS.en.skills.lock }).getAttribute('aria-pressed')).toBe(
        'false'
      )
    )
    expect(within(dialog).getByText(TRANSLATIONS.en.skills.unlockedHint)).toBeTruthy()
    await waitFor(() => expect(card.querySelector('[data-slot="skill-locked-indicator"]')).toBeNull())
  })

  it('offers the working lock toggle for bundled skills on Hermes Market too', async () => {
    await renderMarketSkills()

    fireEvent.click(await screen.findByRole('button', { name: 'arxiv' }))
    const dialog = await screen.findByRole('dialog', { name: 'arxiv' })

    const lockToggle = await within(dialog).findByRole('button', { name: TRANSLATIONS.en.skills.lock })
    expect(lockToggle.getAttribute('data-slot')).toBe('skill-lock-toggle')
    expect(lockToggle.getAttribute('aria-pressed')).toBe('false')

    getSkills.mockResolvedValue([LOCKED_LOCAL_SKILL, { ...BUNDLED_SKILL, locked: true }])
    fireEvent.click(lockToggle)

    await waitFor(() => expect(setSkillLocked).toHaveBeenCalledWith('arxiv', true, 'default'))
    await waitFor(() =>
      expect(
        within(dialog).getByRole('button', { name: TRANSLATIONS.en.skills.locked }).getAttribute('aria-pressed')
      ).toBe('true')
    )
  })

  it('replaces the long SKILL.md preview with the editor in place, handles re-click focus, Escape, and Save', async () => {
    await renderMarketSkills()

    fireEvent.click(await screen.findByRole('button', { name: 'path-simulation' }))
    const dialog = await screen.findByRole('dialog', { name: 'path-simulation' })
    await within(dialog).findByText('Path Simulation Checklist')
    expect(dialog.querySelector('.capability-markdown')).not.toBeNull()

    const editButton = within(dialog).getByRole('button', { name: TRANSLATIONS.en.skills.edit })
    fireEvent.click(editButton)

    const editorTextbox = await within(dialog).findByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' })
    const saveButton = within(dialog).getByRole('button', { name: TRANSLATIONS.en.common.save })
    const cancelButton = within(dialog).getByRole('button', { name: TRANSLATIONS.en.common.cancel })

    expect(saveButton).toBeTruthy()
    expect(cancelButton).toBeTruthy()
    // The 250-line read-only markdown preview must not remain stacked above the editor.
    expect(dialog.querySelector('.capability-markdown')).toBeNull()
    expect(editButton.getAttribute('aria-pressed')).toBe('true')
    await waitFor(() => expect(window.document.activeElement).toBe(editorTextbox))

    // Re-clicking Edit while already open keeps the editor and returns focus to it.
    saveButton.focus()
    expect(window.document.activeElement).toBe(saveButton)
    fireEvent.click(editButton)
    expect(window.document.activeElement).toBe(editorTextbox)

    // Pressing Escape inside the editor closes only the editor, leaving the detail dialog open.
    fireEvent.keyDown(editorTextbox, { key: 'Escape' })
    await waitFor(() => expect(within(dialog).queryByRole('textbox', { name: 'SKILL.md editor' })).toBeNull())
    expect(screen.getByRole('dialog', { name: 'path-simulation' })).toBeTruthy()
    expect(dialog.querySelector('.capability-markdown')).not.toBeNull()

    // Re-open Edit, modify, and Save.
    fireEvent.click(editButton)
    const reopened = await within(dialog).findByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' })
    const updated = `${LONG_SKILL_MD}\n- Updated step\n`
    fireEvent.change(reopened, { target: { value: updated } })
    fireEvent.click(within(dialog).getByRole('button', { name: TRANSLATIONS.en.common.save }))

    await waitFor(() => expect(editLearningNode).toHaveBeenCalledWith('path-simulation', updated, 'default'))
    await waitFor(() => expect(within(dialog).queryByRole('textbox', { name: 'SKILL.md editor' })).toBeNull())
    expect(dialog.querySelector('.capability-markdown')).not.toBeNull()
  })

  it('asks before opening another file over unsaved edits', async () => {
    getSkillContent.mockImplementation(async (name: string, _profile: unknown, file?: string) => ({
      content: file ? `text of ${file}` : LONG_SKILL_MD,
      files: ['references/a.md', 'references/b.md'],
      name,
      path: ''
    }))
    await renderMarketSkills()

    fireEvent.click(await screen.findByRole('button', { name: 'path-simulation' }))
    const dialog = await screen.findByRole('dialog', { name: 'path-simulation' })
    const editor = () => within(dialog).findByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' })
    const fileB = await within(dialog).findByText('references/b.md')

    fireEvent.click(within(dialog).getByText('references/a.md'))
    fireEvent.change(await editor(), { target: { value: 'my edit' } })

    fireEvent.click(fileB)
    const cancelled = await screen.findByRole('dialog', { name: TRANSLATIONS.en.previewDraft.discardTitle })
    fireEvent.click(within(cancelled).getByRole('button', { name: TRANSLATIONS.en.common.cancel }))
    await waitFor(() => expect(screen.queryByText(TRANSLATIONS.en.previewDraft.discardTitle)).toBeNull())
    expect((await editor()).value).toBe('my edit')

    fireEvent.click(fileB)
    fireEvent.click(await screen.findByRole('button', { name: TRANSLATIONS.en.previewDraft.discardConfirm }))
    await waitFor(async () => expect((await editor()).value).toBe('text of references/b.md'))
  })

  it('drops a file still loading when the open one is edited or saved', async () => {
    let arriveB!: () => void
    getSkillContent.mockImplementation(async (name: string, _profile: unknown, file?: string) => {
      if (file === 'references/b.md') {
        await new Promise<void>(resolve => (arriveB = resolve))
      }

      return {
        content: file ? `text of ${file}` : LONG_SKILL_MD,
        files: ['references/a.md', 'references/b.md'],
        name,
        path: ''
      }
    })
    let finishSave!: () => void
    saveSkillFile.mockImplementation(async () => {
      await new Promise<void>(resolve => (finishSave = resolve))

      return { success: true }
    })
    await renderMarketSkills()

    fireEvent.click(await screen.findByRole('button', { name: 'path-simulation' }))
    const dialog = await screen.findByRole('dialog', { name: 'path-simulation' })
    const editor = () => within(dialog).getByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' })
    fireEvent.click(await within(dialog).findByText('references/a.md'))
    await waitFor(() => expect(editor().value).toBe('text of references/a.md'))

    // Typed after the click on b.md, before b.md arrives.
    fireEvent.click(within(dialog).getByText('references/b.md'))
    fireEvent.change(editor(), { target: { value: 'my edit' } })
    await act(async () => arriveB())
    expect(editor().value).toBe('my edit')
    fireEvent.click(within(dialog).getByText('references/b.md'))
    fireEvent.click(await screen.findByRole('button', { name: TRANSLATIONS.en.previewDraft.discardConfirm }))
    await waitFor(() => expect(screen.queryByText(TRANSLATIONS.en.previewDraft.discardTitle)).toBeNull())

    // b.md loads again; Save wins over it, writes a.md and closes a.md.
    fireEvent.click(within(dialog).getByRole('button', { name: TRANSLATIONS.en.common.save }))
    await act(async () => arriveB())
    expect(editor().value).toBe('my edit')
    await act(async () => finishSave())
    expect(saveSkillFile).toHaveBeenCalledWith('path-simulation', 'references/a.md', 'my edit', expect.anything())
    await waitFor(() => expect(within(dialog).queryByRole('textbox', { name: 'SKILL.md editor' })).toBeNull())
  })

  it('keeps Agent → Skills enable switch + lock toggle without an inert header lock glyph', async () => {
    await renderMarketSkills({ embedded: true, fixedMode: 'skills', fixedProfile: 'default' })

    const row = (await screen.findByRole('button', { name: /path-simulation/ })).closest('[data-entry-id]')!
    expect(row.querySelector('[data-slot="skill-locked-indicator"]')).not.toBeNull()
    expect(within(row as HTMLElement).getByRole('switch', { name: 'path-simulation' })).toBeTruthy()

    fireEvent.click(within(row as HTMLElement).getByRole('button', { name: /path-simulation/ }))
    const dialog = await screen.findByRole('dialog', { name: 'path-simulation' })

    expect(dialog.querySelector('[data-slot="skill-locked-indicator"]')).toBeNull()
    expect(within(dialog).getByRole('switch', { name: 'path-simulation' })).toBeTruthy()
    expect(within(dialog).getByRole('button', { name: TRANSLATIONS.en.skills.locked })).toBeTruthy()
  })

  it('docks Classic list view skill editor as MasterDetail bottom DetailPane outside DetailColumn scroll', async () => {
    $shellChoice.set(false)
    $catalogCardView.set(false)

    const { container } = await renderMarketSkills({ surface: 'all' })

    await screen.findByRole('heading', { name: 'path-simulation' })
    await screen.findByText(/Path Simulation Checklist/)

    // Detail header has the switch, not an inert lock indicator.
    const detailColumn = container.querySelector('main')!
    expect(detailColumn.querySelector('[data-slot="skill-locked-indicator"]')).toBeNull()
    expect(within(detailColumn).getByRole('switch', { name: 'path-simulation' })).toBeTruthy()

    fireEvent.click(within(detailColumn).getByRole('button', { name: TRANSLATIONS.en.skills.edit }))

    const editorTextbox = await screen.findByRole('textbox', { name: 'SKILL.md editor' })
    const masterDetail = container.querySelector('.master-detail')!
    // In Classic two-pane list layout, DetailPane docks at the bottom of .master-detail,
    // NOT buried inside DetailColumn's <main> scroll box after the 250-line <pre>.
    expect(masterDetail.contains(editorTextbox)).toBe(true)
    expect(detailColumn.contains(editorTextbox)).toBe(false)
  })

  it('closes the Classic skill editor when search changes the selected skill', async () => {
    $shellChoice.set(false)
    $catalogCardView.set(false)

    const { container } = await renderMarketSkills({ surface: 'all' })

    await screen.findByRole('heading', { name: 'path-simulation' })
    const detailColumn = container.querySelector('main')!
    fireEvent.click(within(detailColumn).getByRole('button', { name: TRANSLATIONS.en.skills.edit }))

    expect(await screen.findByRole('textbox', { name: 'SKILL.md editor' })).toBeTruthy()
    expect(screen.getByText('path-simulation/SKILL.md')).toBeTruthy()

    // Searching for another skill switches the detail pane to arxiv and must close path-simulation's editor.
    const search = screen.getByRole('textbox', { name: TRANSLATIONS.en.catalog.searchSkills })
    fireEvent.change(search, { target: { value: 'arxiv' } })

    await screen.findByRole('heading', { name: 'arxiv' })
    await waitFor(() => expect(screen.queryByRole('textbox', { name: 'SKILL.md editor' })).toBeNull())
    expect(screen.queryByText('path-simulation/SKILL.md')).toBeNull()

    // Clearing search back to path-simulation must not resurrect the stale editor draft.
    fireEvent.change(search, { target: { value: '' } })
    await screen.findByRole('heading', { name: 'path-simulation' })
    expect(screen.queryByRole('textbox', { name: 'SKILL.md editor' })).toBeNull()
  })

  it('takes the discard question down with the Classic editor it belongs to', async () => {
    $shellChoice.set(false)
    $catalogCardView.set(false)
    getSkillContent.mockImplementation(async (name: string, _profile: unknown, file?: string) => ({
      content: file ? `text of ${file}` : LONG_SKILL_MD,
      files: ['references/a.md', 'references/b.md'],
      name,
      path: ''
    }))
    await renderMarketSkills({ surface: 'all' })

    fireEvent.click(await screen.findByText('references/a.md'))
    fireEvent.change(await screen.findByRole('textbox', { name: 'SKILL.md editor' }), { target: { value: 'my edit' } })
    fireEvent.click(screen.getByText('references/b.md'))
    await screen.findByText(TRANSLATIONS.en.previewDraft.discardTitle)

    // The open skill leaves the list (deleted elsewhere): the selection moves on by itself.
    act(() => void queryClient.setQueryData<SkillInfo[]>(skillsQueryKey('default'), [BUNDLED_SKILL]))
    await waitFor(() => expect(screen.queryByText(TRANSLATIONS.en.previewDraft.discardTitle)).toBeNull())
  })

  it('closes the Classic skill editor on narrow viewports when a category filter closes detail even if the first entry stays selected', async () => {
    $shellChoice.set(false)
    $catalogCardView.set(false)

    const originalMatchMedia = window.matchMedia
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      addEventListener: vi.fn(),
      addListener: vi.fn(),
      dispatchEvent: vi.fn(),
      matches: query === '(width < 40rem)',
      media: query,
      onchange: null,
      removeEventListener: vi.fn(),
      removeListener: vi.fn()
    }))

    try {
      const { container } = await renderMarketSkills({ surface: 'all' })

      await screen.findByRole('heading', { name: 'path-simulation' })
      // On narrow screens, tapping a row opens its detail panel (detailOpen = true).
      fireEvent.click(screen.getByRole('button', { name: 'path-simulation' }))
      const detailColumn = container.querySelector('main')!
      fireEvent.click(within(detailColumn).getByRole('button', { name: TRANSLATIONS.en.skills.edit }))
      expect(await screen.findByRole('textbox', { name: 'SKILL.md editor' })).toBeTruthy()

      // Filtering by path-simulation's own category keeps path-simulation as filtered[0] while closing mobile detail.
      fireEvent.click(within(detailColumn).getByRole('button', { name: 'Workflow' }))
      await waitFor(() => expect(screen.queryByRole('textbox', { name: 'SKILL.md editor' })).toBeNull())
    } finally {
      window.matchMedia = originalMatchMedia
    }
  })

  it('preserves an unsaved Classic draft in wide two-pane view when sort or filter keeps the same skill selected', async () => {
    $shellChoice.set(false)
    $catalogCardView.set(false)

    const { container } = await renderMarketSkills({ surface: 'all' })

    await screen.findByRole('heading', { name: 'path-simulation' })
    const detailColumn = container.querySelector('main')!
    fireEvent.click(within(detailColumn).getByRole('button', { name: TRANSLATIONS.en.skills.edit }))

    const editorTextbox = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' })
    const unsaved = `${LONG_SKILL_MD}\n- Unsaved draft line\n`
    fireEvent.change(editorTextbox, { target: { value: unsaved } })

    // Re-sorting to Most used keeps path-simulation (363 uses > 4) selected in wide Classic view.
    fireEvent.click(screen.getByRole('button', { name: new RegExp(TRANSLATIONS.en.catalog.filters) }))
    fireEvent.click(await screen.findByRole('combobox', { name: TRANSLATIONS.en.catalog.sortBy }))
    fireEvent.click(await screen.findByRole('option', { name: TRANSLATIONS.en.catalog.mostUsed }))

    expect(screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' }).value).toBe(unsaved)

    // Filtering by path-simulation's own category also keeps it selected and preserves typed text.
    fireEvent.click(within(detailColumn).getByRole('button', { name: 'Workflow' }))
    expect(screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'SKILL.md editor' }).value).toBe(unsaved)
  })

  it('leaves a collapsed Classic DetailPane height intact when editing inline inside Hermes Market', async () => {
    setPaneHeightOverride('skill-editor', 0)
    await renderMarketSkills()

    fireEvent.click(await screen.findByRole('button', { name: 'path-simulation' }))
    const dialog = await screen.findByRole('dialog', { name: 'path-simulation' })
    const editButton = await within(dialog).findByRole('button', { name: TRANSLATIONS.en.skills.edit })

    fireEvent.click(editButton)
    await within(dialog).findByRole('textbox', { name: 'SKILL.md editor' })
    fireEvent.click(editButton)

    expect($paneHeightOverride('skill-editor').get()).toBe(0)
  })

  it('never marks a revoked row enabled in cache when toggling or rolling back a same-named clean skill', async () => {
    $shellChoice.set(false)
    $catalogCardView.set(false)
    const revokedTwin: SkillInfo = {
      category: 'archive',
      description: 'Revoked notice',
      enabled: false,
      name: 'twin',
      revoked: 'Revoked notice'
    }
    const cleanTwin: SkillInfo = {
      category: 'work',
      description: 'Clean twin',
      enabled: false,
      name: 'twin'
    }
    getSkills.mockResolvedValue([revokedTwin, cleanTwin])

    let resolveToggle!: () => void
    setSkillEnabled.mockImplementationOnce(
      () =>
        new Promise<{ enabled: boolean; name: string; ok: boolean }>(resolve => {
          resolveToggle = () => resolve({ enabled: true, name: 'twin', ok: true })
        })
    )

    await renderMarketSkills({ surface: 'all' })
    const toggle = (await screen.findAllByRole('switch', { name: 'twin' })).at(-1)!

    fireEvent.click(toggle)
    await waitFor(() => expect(setSkillEnabled).toHaveBeenCalledWith('twin', true, 'default'))

    const optimistic = queryClient.getQueryData<SkillInfo[]>(skillsQueryKey('default'))!
    expect(optimistic[0].enabled).toBe(false)
    expect(optimistic[1].enabled).toBe(true)

    await act(async () => {
      resolveToggle()
      await Promise.resolve()
    })

    // Disabling cleanTwin and failing must restore cleanTwin to true without enabling revokedTwin.
    setSkillEnabled.mockRejectedValueOnce(new Error('save failed'))
    await act(async () => {
      queryClient.setQueryData<SkillInfo[]>(skillsQueryKey('default'), [revokedTwin, { ...cleanTwin, enabled: true }])
    })
    fireEvent.click(
      screen.getAllByRole('button', { name: /twin/i }).find(b => b.textContent?.includes('Clean twin')) ??
        screen.getAllByRole('button', { name: /twin/i }).at(-1)!
    )
    fireEvent.click(screen.getAllByRole('switch', { name: 'twin' }).at(-1)!)
    await waitFor(() => {
      const rolledBack = queryClient.getQueryData<SkillInfo[]>(skillsQueryKey('default'))!
      expect(rolledBack[0].enabled).toBe(false)
      expect(rolledBack[1].enabled).toBe(true)
    })
  })
})
