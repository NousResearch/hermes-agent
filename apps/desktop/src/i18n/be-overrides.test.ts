import { afterEach, describe, expect, it } from 'vitest'

import { registerAppLocale, resetAppLocaleRegistry, resolveTranslations } from './registry'

afterEach(() => resetAppLocaleRegistry())

describe('Belarusian pack function overrides', () => {
  it('uses Belarusian plural forms instead of the pack template', () => {
    registerAppLocale(
      'be',
      {
        translations: { 'simplifiedAgents.chatCount': '{0} чатаў', 'simplifiedAgents.chatCountAtLeast': '{0}+ чатаў' }
      },
      'backend'
    )

    const t = resolveTranslations('be', 'classic')

    expect(t.simplifiedAgents.chatCount(1)).toBe('1 чат')
    expect(t.simplifiedAgents.chatCount(3)).toBe('3 чаты')
    expect(t.simplifiedAgents.chatCount(5)).toBe('5 чатаў')
    expect(t.simplifiedAgents.chatCount(22)).toBe('22 чаты')
    expect(t.simplifiedAgents.chatCountAtLeast(2)).toBe('2+ чаты')
  })

  it('keeps the rotating composer starters in Belarusian', () => {
    registerAppLocale('be', { translations: {} }, 'backend')

    const t = resolveTranslations('be', 'classic')

    expect(t.composer.portalPlaceholders.map(starter => starter('Critic'))).toEqual([
      'Спытайце ў Critic што заўгодна',
      'Дайце Critic задачу',
      'Аўтаматызуйце што-небудзь з Critic'
    ])
  })

  it('localizes the sidebar worktree branch-off wrapper', () => {
    registerAppLocale('be', { translations: {} }, 'backend')

    const t = resolveTranslations('be', 'classic')

    expect(t.sidebar.projects.branchOff()).toEqual({ after: '', before: 'адгалінаванне ад ' })
  })
})
