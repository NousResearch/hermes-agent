/**
 * The dashboard's kanban catalogue in French. Decision T: the kanban block of
 * `web/src/i18n/fr.ts` covers the whole `en` block, and the band labels drop the
 * retired visibility qualifier (the band lists the whole scope, visible cards
 * included, so "hors écran" would be a false property announced to screen
 * readers).
 *
 * Generic by construction: the completeness case walks the English block, so a
 * key added to `en` and forgotten in `fr` fails by name.
 */
import { describe, expect, it } from 'vitest'

import { en } from '../i18n/en'
import { fr } from '../i18n/fr'

type Block = Record<string, unknown>

const enKanban = en.kanban as unknown as Block
const frKanban = fr.kanban as unknown as Block

/** Every leaf of a block, as `[dotted path, value]`, in declaration order. */
const leaves = (node: Block, prefix = ''): [string, unknown][] =>
  Object.entries(node).flatMap(([key, value]) => {
    const path = prefix ? `${prefix}.${key}` : key
    return value && typeof value === 'object'
      ? leaves(value as Block, path)
      : ([[path, value]] as [string, unknown][])
  })

const at = (block: Block, path: string): unknown =>
  path.split('.').reduce<unknown>((node, part) => (node as Block | undefined)?.[part], block)

const text = (path: string): unknown => at(frKanban, path)

describe('display fr catalog: the kanban block', () => {
  it('translates every key of the English kanban block, with a non-empty text', () => {
    const untranslated = leaves(enKanban).flatMap(([path]) => {
      const value = text(path)
      if (typeof value !== 'string') return [`${path}: missing`]
      return value.trim().length > 0 ? [] : [`${path}: empty`]
    })

    expect(untranslated, 'web/src/i18n/fr.ts must translate every kanban key of en.ts').toEqual([])
  })

  // The keys the dashboard table rendered in English before decision T. The two
  // confirmations live under `trash`, and `taskTitleLabel` was missing too.
  const ENGLISH_BEFORE: readonly string[] = [
    'needsAssignee',
    'needsAssigneeHint',
    'confirmScheduled',
    'newTaskTitle',
    'taskTitleLabel',
    'assigneeLabel',
    'assigneeLabelHint',
    'skillsLabel',
    'skillsLabelHint',
    'parentLabel',
    'parentLabelHint',
    'create',
    'boardSettings',
    'boardSettingsTitle',
    'boardSettingsTitleFor',
    'projectDirectoryOverrideHint',
    'saving',
    'commentHint',
    'commentHintTitle',
    'trash.confirmTitle',
    'trash.confirmManyTitle'
  ]

  it('leaves no English text on the keys that used to fall back', () => {
    const notFrench = ENGLISH_BEFORE.flatMap(path => {
      const value = text(path)
      if (typeof value !== 'string' || value.trim().length === 0) return [`${path}: not translated`]
      return value === at(enKanban, path) ? [`${path}: still the English text`] : []
    })

    expect(notFrench, 'these kanban keys must read French, not the English text').toEqual([])
  })

  // The band, its counter and the two keyboard hints: no label may claim a
  // visibility the band does not filter on any more.
  const BAND_LABELS: readonly string[] = [
    'dependencyNavGroupLabel',
    'dependencyNavTotalTooltip',
    'dependencyNavCountTooltip',
    'dependencyStepKeysHelp',
    'dependencyKeysHint'
  ]

  it('no French band label keeps the retired visibility qualifier', () => {
    const stillQualified = BAND_LABELS.filter(path => String(text(path)).toLowerCase().includes('hors écran'))

    expect(stillQualified, 'the band lists the whole scope: "hors écran" must be gone from these labels').toEqual([])
  })
})
