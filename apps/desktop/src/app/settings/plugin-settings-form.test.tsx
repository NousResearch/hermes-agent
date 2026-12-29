import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { PluginSettingField } from '@/store/agent-plugins'

import {
  collectChanges,
  fieldLabel,
  humanizeSettingKey,
  initialDraft,
  joinSentences,
  PluginSettingsForm
} from './plugin-settings-form'

const FIELDS: PluginSettingField[] = [
  {
    description: 'Service endpoint',
    key: 'api_url',
    label: 'API URL',
    required: true,
    type: 'string',
    value: 'https://a'
  },
  { description: '', key: 'retries', label: 'Retries', required: false, type: 'number', value: 3 },
  { description: '', key: 'verbose', label: 'Verbose', required: false, type: 'boolean', value: false },
  {
    choices: ['fast', 'careful'],
    description: '',
    key: 'mode',
    label: 'Mode',
    required: false,
    type: 'enum',
    value: 'fast'
  },
  {
    description: 'Token',
    env: 'DEMO_API_KEY',
    has_value: true,
    key: 'api_key',
    label: 'API key',
    required: false,
    type: 'secret'
  },
  { description: '', key: 'extra', label: 'Extra', required: false, type: 'json', value: { a: 1 } }
]

describe('PluginSettingsForm (#46600, #87934)', () => {
  afterEach(cleanup)

  it('renders one control per schema type from the table, secrets masked with no value echoed', () => {
    render(
      <PluginSettingsForm disabled={false} fields={FIELDS} idPrefix="p" onSave={vi.fn(async () => true)} title="Demo" />
    )

    expect((screen.getByLabelText('API URL') as HTMLInputElement).value).toBe('https://a')
    expect((screen.getByLabelText(/^Retries/) as HTMLInputElement).type).toBe('number')
    expect(screen.getByRole('switch', { name: 'Verbose' }).getAttribute('aria-checked')).toBe('false')
    expect(screen.getByRole('combobox', { name: 'Mode' })).toBeTruthy()
    const secret = screen.getByLabelText(/^API key/) as HTMLInputElement
    expect(secret.type).toBe('password')
    expect(secret.value).toBe('')
    expect(secret.placeholder).toContain('set')
    expect((screen.getByLabelText(/^Extra/) as HTMLTextAreaElement).value).toBe(JSON.stringify({ a: 1 }, null, 2))
    // Nothing changed yet → nothing to save.
    expect((screen.getByRole('button', { name: 'Save settings' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('submits only what changed, coerced to wire types, secrets routed by env name; clears secrets after save', async () => {
    const onSave = vi.fn(async () => true)
    render(<PluginSettingsForm disabled={false} fields={FIELDS} idPrefix="p" onSave={onSave} title="Demo" />)

    fireEvent.change(screen.getByLabelText(/^Retries/), { target: { value: '9' } })
    fireEvent.click(screen.getByRole('switch', { name: 'Verbose' }))
    fireEvent.change(screen.getByLabelText(/^API key/), { target: { value: 'sk-x' } })
    fireEvent.submit(screen.getByTestId('p-settings-form'))

    await vi.waitFor(() =>
      expect(onSave).toHaveBeenCalledWith({ secrets: { DEMO_API_KEY: 'sk-x' }, values: { retries: 9, verbose: true } })
    )
    await vi.waitFor(() => expect((screen.getByLabelText(/^API key/) as HTMLInputElement).value).toBe(''))

    // A value the plugin cannot accept never reaches the backend.
    expect(() => collectChanges(FIELDS, { ...initialDraft(FIELDS), mode: 'reckless' })).toThrow(/Mode/)
    expect(() => collectChanges(FIELDS, { ...initialDraft(FIELDS), retries: 'five' })).toThrow(/number/)
  })

  it('supports object_list add, edit, remove, max_items, and routes per-item secrets separately from values', async () => {
    const objectListField: PluginSettingField = {
      description: 'Connected WordPress sites',
      env_prefix: 'WP_SYNC_SITES',
      fields: [
        { description: '', key: 'url', label: 'Site URL', required: true, type: 'string' },
        { default: 2, description: '', key: 'retries', label: 'Retries', required: false, type: 'number' },
        { description: '', key: 'password', label: 'Application password', required: false, type: 'secret' }
      ],
      item_label: 'Site',
      item_secrets: {
        id1: { password: { env: 'WP_SYNC_SITES_ID1_PASSWORD', has_value: true } }
      },
      key: 'sites',
      label: 'WordPress sites',
      max_items: 2,
      required: false,
      type: 'object_list',
      value: [{ id: 'id1', retries: 2, url: 'https://one.example' }]
    }
    const onSave = vi.fn(async (_changes: { secrets: Record<string, string>; values: Record<string, unknown> }) => true)
    render(
      <PluginSettingsForm
        disabled={false}
        fields={[objectListField]}
        idPrefix="wp"
        onSave={onSave}
        title="WP Sync"
      />
    )

    expect(screen.getByText('Site 1')).toBeTruthy()
    const existingSecret = screen.getByLabelText(/^Application password/) as HTMLInputElement
    expect(existingSecret.type).toBe('password')
    expect(existingSecret.value).toBe('')
    expect(existingSecret.placeholder).toContain('set')

    // Add a second item (reaches max_items = 2).
    fireEvent.click(screen.getByRole('button', { name: 'Add Site' }))
    expect(screen.getByText('Site 2')).toBeTruthy()
    expect((screen.getByRole('button', { name: 'Add Site' }) as HTMLButtonElement).disabled).toBe(true)

    const urls = screen.getAllByLabelText(/^Site URL/) as HTMLInputElement[]
    const passwords = screen.getAllByLabelText(/^Application password/) as HTMLInputElement[]
    fireEvent.change(urls[1], { target: { value: 'https://two.example' } })
    fireEvent.change(passwords[1], { target: { value: 'app-pw-2' } })

    fireEvent.submit(screen.getByTestId('wp-settings-form'))

    await vi.waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    const payload = onSave.mock.calls[0][0] as {
      secrets: Record<string, string>
      values: { sites: { id: string; retries: number; url: string }[] }
    }
    expect(payload.values.sites).toHaveLength(2)
    expect(payload.values.sites[0]).toEqual({ id: 'id1', retries: 2, url: 'https://one.example' })
    const id2 = payload.values.sites[1].id
    expect(payload.values.sites[1]).toEqual({ id: id2, retries: 2, url: 'https://two.example' })
    expect('password' in payload.values.sites[1]).toBe(false)
    expect(payload.secrets).toEqual({ [`WP_SYNC_SITES_${id2.toUpperCase()}_PASSWORD`]: 'app-pw-2' })

    // Invalid number inside an item throws before returning any secrets.
    expect(() =>
      collectChanges(
        [objectListField],
        {
          sites: JSON.stringify([
            { id: 'id1', secrets: { password: 'should-not-leak' }, values: { retries: 'bad', url: 'https://one.example' } }
          ])
        }
      )
    ).toThrow(/Site 1 .* number/)
  })
})

describe('plugin settings labels and helper copy', () => {
  it('humanizes keys in sentence case, keeping acronyms upper-case', () => {
    expect(humanizeSettingKey('daily_budget')).toBe('Daily budget')
    expect(humanizeSettingKey('remind_me')).toBe('Remind me')
    expect(humanizeSettingKey('maps_api_key')).toBe('Maps API key')
    expect(humanizeSettingKey('webhook_url')).toBe('Webhook URL')
    expect(humanizeSettingKey('mcp_server_id')).toBe('MCP server ID')
    expect(humanizeSettingKey('apiBaseURL')).toBe('API base URL')
    expect(humanizeSettingKey('allowed-channel-ids')).toBe('Allowed channel IDs')
    expect(humanizeSettingKey('units')).toBe('Units')
  })

  it("prefers the manifest's label/title over the humanized key", () => {
    expect(fieldLabel({ key: 'units', label: 'Unit system' })).toBe('Unit system')
    // The backend falls back to the bare key when the manifest gave no label.
    expect(fieldLabel({ key: 'maps_api_key', label: 'maps_api_key' })).toBe('Maps API key')
  })

  it('ends each sentence before the next begins and drops blanks', () => {
    expect(joinSentences('Optional maps key', 'Stored in .env.')).toBe('Optional maps key. Stored in .env.')
    expect(joinSentences('Already ends.', 'Next')).toBe('Already ends. Next')
    expect(joinSentences('Ask first?', 'Then save.')).toBe('Ask first? Then save.')
    expect(joinSentences('', '  Only this  ', undefined)).toBe('Only this')
    expect(joinSentences('Lone description')).toBe('Lone description')
  })
})
