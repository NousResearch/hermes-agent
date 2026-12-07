// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterAll, afterEach, describe, expect, it, vi } from 'vitest'

import { SettingsOwnerContext } from '@/app/settings/profile-scope'
import { registerPluginLocales } from '@/i18n/plugin-i18n'

// @ts-expect-error - the bundled plugin is plain JavaScript without declarations.
import * as plugin from '../plugins/chat-import/plugin.js'

const disposeLocales = registerPluginLocales(plugin.ID, plugin.LOCALES)

const PREVIEW = {
  conversations: [
    { id: 'c1', messages: 4, title: 'Trip plans' },
    { id: 'c2', messages: 2, title: 'Recipes' },
    { id: 'c3', messages: 1, title: 'Taxes' }
  ],
  provider: 'chatgpt',
  providerName: 'ChatGPT',
  uploadId: 'up_1'
}

function restError(status: number, body: unknown) {
  return new Error(`Error invoking remote method 'hermes:api': Error: ${status}: ${JSON.stringify(body)}`)
}

function fakeApi(overrides: Record<string, unknown> = {}) {
  return {
    cancel: vi.fn().mockResolvedValue({ status: 'importing' }),
    job: vi.fn(),
    previewFile: vi.fn().mockResolvedValue(PREVIEW),
    previewUnitalk: vi.fn().mockResolvedValue({ ...PREVIEW, provider: 'unitalk', providerName: 'Unitalk' }),
    startImport: vi.fn().mockResolvedValue({ jobId: 'job_1' }),
    ...overrides
  }
}

function renderPage(api: ReturnType<typeof fakeApi>, props: Record<string, unknown> = {}) {
  const openExternal = vi.fn()
  const signIn = vi.fn()
  render(<plugin.ChatImportPage api={api} openExternal={openExternal} pollMs={5} signIn={signIn} {...props} />)

  return { openExternal, signIn }
}

function chooseFile(name = 'chatgpt.zip') {
  const file = new File(['zip'], name, { type: 'application/zip' })
  fireEvent.change(screen.getByLabelText('Choose file'), { target: { files: [file] } })

  return file
}

afterEach(() => cleanup())
afterAll(() => disposeLocales())

describe('registration', () => {
  it('lists the import page under Settings ▸ Memory & Context', () => {
    const registerSettingsPage = vi.fn()

    plugin.default.register({
      i18n: { register: vi.fn(), t: (key: string) => key },
      os: { openExternal: vi.fn() },
      registerSettingsPage,
      rest: vi.fn()
    })

    expect(registerSettingsPage).toHaveBeenCalledOnce()
    expect(registerSettingsPage.mock.calls[0]![0]).toMatchObject({ id: 'import', section: 'memory' })
  })
})

describe('createImportApi', () => {
  it('uploads the export as the single file the backend reads', async () => {
    const rest = vi.fn().mockResolvedValue(PREVIEW)
    const api = plugin.createImportApi(rest, vi.fn())
    const file = new File(['zip-bytes'], 'export.zip', { type: 'application/zip' })

    await api.previewFile(file)

    const [path, options] = rest.mock.calls[0]
    expect(path).toBe('/preview')
    expect(options.method).toBe('POST')
    expect(options.upload.filename).toBe('export.zip')
    expect(options.upload.contentType).toBe('application/zip')
    expect(new TextDecoder().decode(options.upload.bytes)).toBe('zip-bytes')
  })

  it('sends a Convex template token to the Unitalk preview', async () => {
    const rest = vi.fn().mockResolvedValue(PREVIEW)
    const getToken = vi.fn().mockResolvedValue('convex-jwt')
    const api = plugin.createImportApi(rest, plugin.convexTokenGetter({ getToken }))

    await api.previewUnitalk()

    expect(getToken).toHaveBeenCalledWith({ template: 'convex' })
    expect(rest).toHaveBeenCalledWith(
      '/unitalk/preview',
      expect.objectContaining({ body: { token: 'convex-jwt' }, method: 'POST' })
    )
  })

  it('stops before calling the backend when nobody is signed in', async () => {
    const rest = vi.fn()
    const api = plugin.createImportApi(rest, plugin.convexTokenGetter(undefined))

    await expect(api.previewUnitalk()).rejects.toThrow(plugin.SIGNED_OUT)
    expect(rest).not.toHaveBeenCalled()
  })

  it('addresses jobs by id', async () => {
    const rest = vi.fn().mockResolvedValue({})
    const api = plugin.createImportApi(rest, vi.fn())

    await api.startImport('up_1', ['c1'])
    await api.job('job/1')
    await api.cancel('job/1')

    expect(rest.mock.calls).toEqual([
      ['/import', { body: { ids: ['c1'], uploadId: 'up_1' }, method: 'POST' }],
      ['/jobs/job%2F1'],
      ['/jobs/job%2F1/cancel', { method: 'POST' }]
    ])
  })

  it("sends every call to the agent it imports into, so the job's polls reach the same backend", async () => {
    const rest = vi.fn().mockResolvedValue({})
    const scope = { connectionId: 'local', profile: 'emma' }
    const api = plugin.createImportApi(rest, vi.fn(), scope)

    await api.startImport('up_1', ['c1'])
    await api.job('job_1')
    await api.cancel('job_1')

    expect(rest.mock.calls.map(([, options]) => options.scope)).toEqual([scope, scope, scope])
  })
})

describe('AgentChatImportPage', () => {
  it("imports into the agent whose settings show it", async () => {
    const rest = vi.fn().mockResolvedValue(PREVIEW)

    render(
      <SettingsOwnerContext.Provider value={{ connectionId: 'local', profile: 'emma' }}>
        <plugin.AgentChatImportPage getConvexToken={vi.fn()} openExternal={vi.fn()} rest={rest} signIn={vi.fn()} />
      </SettingsOwnerContext.Provider>
    )
    chooseFile()

    await waitFor(() => expect(rest).toHaveBeenCalled())
    expect(rest.mock.calls[0]![0]).toBe('/preview')
    expect(rest.mock.calls[0]![1].scope).toEqual({ connectionId: 'local', profile: 'emma' })
  })

  it('imports into the active agent from app Settings', async () => {
    const rest = vi.fn().mockResolvedValue(PREVIEW)

    render(<plugin.AgentChatImportPage getConvexToken={vi.fn()} openExternal={vi.fn()} rest={rest} signIn={vi.fn()} />)
    chooseFile()

    await waitFor(() => expect(rest).toHaveBeenCalled())
    expect(rest.mock.calls[0]![1].scope).toBeUndefined()
  })
})

describe('describeFailure', () => {
  it('reads the detail, step and request id the plugin API returns', () => {
    const failure = plugin.describeFailure(
      restError(502, { detail: 'Unitalk chats could not be read', requestId: 'hermes_ab', step: 'convex_request' })
    )

    expect(failure).toMatchObject({
      message: 'Unitalk chats could not be read',
      requestId: 'hermes_ab',
      signedOut: false,
      step: 'convex_request'
    })
  })
})

describe('ChatImportPage', () => {
  it('previews an export, imports the chosen conversations and reports the result', async () => {
    const api = fakeApi({
      job: vi
        .fn()
        .mockResolvedValueOnce({ completedIds: ['c1'], id: 'job_1', status: 'importing', total: 2 })
        .mockResolvedValue({
          completedIds: ['c1', 'c3'],
          failed: { c3: 'refused' },
          id: 'job_1',
          imported: ['c1'],
          skipped: [],
          status: 'completed',
          total: 2
        })
    })

    renderPage(api)

    const file = chooseFile()
    expect(await screen.findByText('ChatGPT: 3 conversations')).toBeTruthy()
    expect(api.previewFile).toHaveBeenCalledWith(file)

    fireEvent.click(screen.getByRole('checkbox', { name: /Recipes/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Import 2 conversations' }))

    expect(await screen.findByText('Import finished')).toBeTruthy()
    expect(api.startImport).toHaveBeenCalledWith('up_1', ['c1', 'c3'])
    expect(screen.getByText('1 conversation imported')).toBeTruthy()
    expect(screen.getByText('1 conversation failed')).toBeTruthy()
    expect(screen.getByText('Taxes: refused')).toBeTruthy()
  })

  it('selects and clears every conversation at once', async () => {
    renderPage(fakeApi())
    chooseFile()
    await screen.findByText('ChatGPT: 3 conversations')

    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all' }))
    expect((screen.getByRole('button', { name: /^Import/ }) as HTMLButtonElement).disabled).toBe(true)

    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all' }))
    expect(screen.getByRole('button', { name: 'Import 3 conversations' })).toBeTruthy()
  })

  it('cancels a running import', async () => {
    const api = fakeApi({
      job: vi
        .fn()
        .mockResolvedValueOnce({ completedIds: [], id: 'job_1', status: 'importing', total: 3 })
        .mockResolvedValue({
          completedIds: ['c1'],
          failed: {},
          id: 'job_1',
          imported: ['c1'],
          skipped: [],
          status: 'cancelled',
          total: 3
        })
    })

    renderPage(api, { pollMs: 50 })
    chooseFile()
    fireEvent.click(await screen.findByRole('button', { name: 'Import 3 conversations' }))

    fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))

    expect(api.cancel).toHaveBeenCalledWith('job_1')
    expect(await screen.findByText('Import cancelled')).toBeTruthy()
  })

  it('points a Claude manifest at the ZIP to download', async () => {
    const api = fakeApi({
      previewFile: vi.fn().mockRejectedValue(
        restError(409, {
          detail: {
            error: 'data_file_required',
            exportUrl: 'https://claude.ai/export/b',
            filename: 'conversations-000.zip'
          },
          requestId: 'hermes_1',
          step: 'manifest_read'
        })
      )
    })

    const { openExternal } = renderPage(api)

    chooseFile('manifest.json')
    fireEvent.click(await screen.findByRole('button', { name: 'Open the Claude download' }))

    expect(screen.getByText(/Download conversations-000\.zip from Claude/)).toBeTruthy()
    expect(openExternal).toHaveBeenCalledWith('https://claude.ai/export/b')
  })

  it('shows where a failed preview broke, with the request id', async () => {
    const api = fakeApi({
      previewFile: vi
        .fn()
        .mockRejectedValue(
          restError(400, {
            detail: 'No valid conversations found in the export archive.',
            requestId: 'hermes_9',
            step: 'archive_read'
          })
        )
    })

    renderPage(api)

    chooseFile()

    expect(
      await screen.findByText(
        'No valid conversations found in the export archive. (failed at reading the archive, ref hermes_9)'
      )
    ).toBeTruthy()
  })

  it('asks a signed-out user to sign in before loading Unitalk chats', async () => {
    const api = fakeApi({ previewUnitalk: vi.fn().mockRejectedValue(new Error(plugin.SIGNED_OUT)) })
    const { signIn } = renderPage(api)

    fireEvent.click(screen.getByRole('button', { name: 'Unitalk' }))
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Load chats' })))
    fireEvent.click(await screen.findByRole('button', { name: 'Sign in' }))

    expect(screen.getByText('Sign in to Unitalk to import your chats.')).toBeTruthy()
    expect(signIn).toHaveBeenCalled()
  })

  it('loads Unitalk chats into the same picker', async () => {
    const api = fakeApi()
    renderPage(api)

    fireEvent.click(screen.getByRole('button', { name: 'Unitalk' }))
    fireEvent.click(screen.getByRole('button', { name: 'Load chats' }))

    await waitFor(() => expect(screen.getByText('Unitalk: 3 conversations')).toBeTruthy())
    expect(api.previewUnitalk).toHaveBeenCalled()
  })
})
