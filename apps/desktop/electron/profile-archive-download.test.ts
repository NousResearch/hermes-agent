import fs from 'node:fs/promises'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import os from 'node:os'
import path from 'node:path'

import { expect, test, vi } from 'vitest'

import { createGatewayDownloader } from './gateway-download-router'
import { createProfileArchiveDownloader } from './profile-archive-download'

// #170264: Export Agent on a remote machine posted this computer's save path to that machine, which wrote
// a file of that name there, and gave up after 60 s while the machine was still packing.
test('an export is streamed from the machine that owns the agent to the picked file, whose path is never sent', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'agent-export-'))
  const destination = path.join(dir, 'picked agent.tar.gz')
  const requests: { body: string; method?: string; token: unknown; url?: string }[] = []

  const server = http.createServer(async (request, response) => {
    let body = ''

    for await (const chunk of request) {
      body += chunk
    }

    requests.push({ body, method: request.method, token: request.headers['x-hermes-session-token'], url: request.url })
    response.writeHead(200, { 'content-disposition': 'attachment; filename="work.tar.gz"' }).end('archive bytes')
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))

  const connection = {
    authMode: 'token' as const,
    baseUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    token: 'owner'
  }

  const send = vi.fn(async (request: Record<string, any>) => request.save(connection, request.path))
  const showSaveDialog = vi.fn(async () => ({ canceled: false, filePath: destination }))

  const exportArchive = createProfileArchiveDownloader({
    backendProfile: profile => (profile === 'mara' ? 'default' : undefined),
    download: createGatewayDownloader({
      ensureNativeAccessToken: async () => null,
      getSession: () => null,
      headersFor: () => ({}),
      request: () => {
        throw new Error('not an OAuth connection')
      }
    }),
    send,
    showSaveDialog
  })

  try {
    const options = { extraFiles: { 'desktop.json': '{}' }, title: 'Export agent' }

    await expect(exportArchive(null, { ...options, connectionId: 'ssh-1', profile: 'work' })).resolves.toEqual({
      filename: 'work.tar.gz',
      path: destination
    })
    expect(await fs.readFile(destination, 'utf8')).toBe('archive bytes')
    expect(send).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'ssh-1', profile: 'work' }))
    expect(requests).toEqual([
      {
        body: JSON.stringify({ extra_files: { 'desktop.json': '{}' } }),
        method: 'POST',
        token: 'owner',
        url: '/api/profiles/work/export/download'
      }
    ])

    // An alias of a per-agent remote is exported under the name that remote knows it by.
    await exportArchive(null, { ...options, profile: 'mara' })
    expect(requests.at(-1)?.url).toBe('/api/profiles/default/export/download')

    showSaveDialog.mockResolvedValueOnce({ canceled: true, filePath: '' })
    await expect(exportArchive(null, { ...options, profile: 'work' })).resolves.toBeNull()
    expect(requests).toHaveLength(2)
  } finally {
    server.close()
    await fs.rm(dir, { recursive: true })
  }
})
