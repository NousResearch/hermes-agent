import { describe, expect, it } from 'vitest'

import { Settings2, SlidersHorizontal, Wrench } from '@/lib/icons'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import {
  buildConfigSearchEntries,
  buildCredentialSearchEntries,
  credentialSettingsView,
  filterSettingsSearchEntries,
  mergeDuplicatePageEntries
} from './settings-search'
import { configFieldAliases } from './settings-search-keywords'
import { envVar } from './test-utils'

const searchCopy = {
  fieldDescriptions: {
    'display.personality': 'Choose how Hermes sounds in conversation.',
    'tts.edge.voice': 'Voice used by Edge TTS.'
  },
  fieldLabels: {
    'display.personality': 'Personality',
    'tts.edge.voice': 'Edge voice',
    'tts.openai.voice': 'OpenAI voice'
  },
  sections: {
    chat: 'Chat',
    voice: 'Voice'
  }
}

describe('settings search index', () => {
  it('builds config results from renderable schema fields with exact deep links', () => {
    const schema: Record<string, ConfigFieldSchema> = {
      'display.personality': { type: 'select' },
      'tts.edge.voice': { type: 'string' },
      'tts.openai.voice': { type: 'string' }
    }

    const config = {
      display: { personality: 'default' },
      tts: { provider: 'edge', edge: { voice: '' }, openai: { voice: '' } }
    } as unknown as HermesConfigRecord

    const entries = buildConfigSearchEntries(schema, config, searchCopy)

    expect(entries.map(entry => entry.id)).toEqual([
      'config-field:display.personality',
      'config-field:tts.provider',
      // Unset (autodetect) is still a provider choice the page draws, so search finds it.
      'config-field:stt.provider',
      'config-field:tts.edge.voice'
    ])
    expect(entries[0]).toMatchObject({
      context: 'Chat',
      description: 'Choose how Hermes sounds in conversation.',
      label: 'Personality',
      target: { field: 'display.personality', view: 'config:chat' }
    })
    expect(entries.some(entry => entry.id === 'config-field:tts.openai.voice')).toBe(false)
  })

  it('discovers future tool and setting entries entirely from backend metadata', () => {
    const vars = {
      FUTURE_CRAWLER_API_KEY: envVar('tool', {
        description: 'Fetch structured pages from a new crawler.',
        tools: ['future_crawl'],
        url: 'https://future.example/keys'
      }),
      FUTURE_GATEWAY_URL: envVar('setting', { description: 'Route gateway traffic.' }),
      TELEGRAM_BOT_TOKEN: envVar('messaging', { channel_managed: true }),
      MODEL_PROVIDER_API_KEY: envVar('provider')
    }

    const entries = buildCredentialSearchEntries(
      vars,
      { custom: 'Custom', settings: 'Settings', tools: 'Tools' },
      { custom: SlidersHorizontal, settings: Settings2, tools: Wrench }
    )

    expect(entries.map(entry => entry.id)).toEqual([
      'credential:FUTURE_CRAWLER_API_KEY',
      'credential:FUTURE_GATEWAY_URL'
    ])
    expect(entries[0]).toMatchObject({
      context: 'Tools',
      label: 'FUTURE CRAWLER',
      target: { key: 'FUTURE_CRAWLER_API_KEY', keysView: 'tools', view: 'keys' }
    })
    expect(filterSettingsSearchEntries(entries, 'structured crawler')).toHaveLength(1)
    expect(filterSettingsSearchEntries(entries, 'future_crawl')[0]?.id).toBe('credential:FUTURE_CRAWLER_API_KEY')
    expect(filterSettingsSearchEntries(entries, 'gateway traffic')[0]?.id).toBe('credential:FUTURE_GATEWAY_URL')
  })

  it('shares the Tools, Settings, and Custom category boundary with the rendered page', () => {
    expect(credentialSettingsView(envVar('tool'))).toBe('tools')
    expect(credentialSettingsView(envVar('setting'))).toBe('settings')
    expect(credentialSettingsView(envVar('messaging'))).toBe('settings')
    expect(credentialSettingsView(envVar('custom'))).toBe('custom')
    expect(credentialSettingsView(envVar('messaging', { channel_managed: true }))).toBeNull()
    expect(credentialSettingsView(envVar('custom', { channel_managed: true }))).toBeNull()
    expect(credentialSettingsView(envVar('provider'))).toBeNull()
  })

  it('routes custom entries to the Custom sub-view with its own context and deep link', () => {
    const entries = buildCredentialSearchEntries(
      { MY_SERVICE_API_KEY: envVar('custom') },
      { custom: 'Custom', settings: 'Settings', tools: 'Tools' },
      { custom: SlidersHorizontal, settings: Settings2, tools: Wrench }
    )

    expect(entries).toHaveLength(1)
    expect(entries[0]).toMatchObject({
      context: 'Custom',
      label: 'MY_SERVICE_API_KEY',
      target: { key: 'MY_SERVICE_API_KEY', keysView: 'custom', view: 'keys' }
    })
  })

  it('uses AND matching across labels, context, descriptions, and raw keys', () => {
    const entries = buildCredentialSearchEntries(
      {
        BRAVE_SEARCH_API_KEY: envVar('tool', { description: 'Search public web pages.' }),
        FIRECRAWL_API_KEY: envVar('tool', { description: 'Extract public web pages.' })
      },
      { custom: 'Custom', settings: 'Settings', tools: 'Tools' },
      { custom: SlidersHorizontal, settings: Settings2, tools: Wrench }
    )

    expect(filterSettingsSearchEntries(entries, 'brave tools')[0]?.id).toBe('credential:BRAVE_SEARCH_API_KEY')
    expect(filterSettingsSearchEntries(entries, 'firecrawl extract')[0]?.id).toBe('credential:FIRECRAWL_API_KEY')
    expect(filterSettingsSearchEntries(entries, 'brave extract')).toEqual([])
  })

  it('ranks the model rows by the words users actually type', () => {
    const schema: Record<string, ConfigFieldSchema> = {
      fallback_providers: { type: 'array' },
      'delegation.model': { type: 'string' },
      'delegation.provider': { type: 'string' },
      'delegation.max_iterations': { type: 'integer' }
    }
    const config = {
      fallback_providers: ['provider:model'],
      delegation: { model: 'provider:model', max_iterations: 2, provider: 'provider' }
    } as unknown as HermesConfigRecord
    const entries = buildConfigSearchEntries(schema, config, { ...searchCopy, sections: { ...searchCopy.sections, model: 'Model' } })

    const ids = (query: string) => filterSettingsSearchEntries(entries, query).map(entry => entry.id)

    expect(ids('fallback')[0]).toBe('config-field:fallback_providers')
    expect(ids('backup model')[0]).toBe('config-field:fallback_providers')
    expect(ids('rate limit')[0]).toBe('config-field:fallback_providers')
    expect(ids('subagent model')[0]).toBe('config-field:delegation.model')
    expect(ids('delegation')[0]).toBe('config-field:delegation.model')
    expect(ids('fallbk')[0]).toBe('config-field:fallback_providers')
    expect(configFieldAliases('delegation.model')).toContain('subagent model')
  })

  it('drops a page row when a field already names the same place and keeps its words', () => {
    const page = {
      aliases: ['backup model', 'rate limit'],
      context: 'Model',
      icon: Settings2,
      id: 'settings-page:config:model:fallbacks',
      keywords: ['Model', 'fallbacks'],
      label: 'Fallback models',
      target: { subpage: 'fallbacks', view: 'config:model' }
    }
    const field = {
      ...page,
      aliases: ['fallback'],
      id: 'config-field:fallback_providers',
      keywords: [],
      label: 'Fallback Models',
      target: { field: 'fallback_providers', view: 'config:model' }
    }

    const result = mergeDuplicatePageEntries([page], [field])

    expect(result.pageEntries).toEqual([])
    expect(result.fieldEntries[0].aliases).toEqual(expect.arrayContaining(['fallback', 'backup model', 'rate limit']))
    expect(result.fieldEntries[0].keywords).toEqual(expect.arrayContaining(['Model', 'fallbacks']))

    const otherView = mergeDuplicatePageEntries([{ ...page, target: { subpage: 'fallbacks', view: 'config:other' } }], [field])

    expect(otherView.pageEntries).toHaveLength(1)
  })
})
