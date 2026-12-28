import assert from 'node:assert/strict'

import { test } from 'vitest'

import { connectionTargetKey } from './connection-target'
import { updateAllConnections, updateAllSelection, updateConnectionsBeforeLocal, urlUpdateRow } from './update-order'

test('a local handoff waits for remote updates that outlive its exit deadline', async () => {
  let finishRemote: () => void = () => {}

  const remote = new Promise<void>(resolve => {
    finishRemote = resolve
  })

  const started: string[] = []
  const connections = [{ kind: 'local' }, { kind: 'ssh' }, { kind: 'remote' }]

  const result = updateConnectionsBeforeLocal(connections, async connection => {
    started.push(connection.kind)

    if (connection.kind === 'ssh') {
      await remote
    }

    return connection.kind
  })

  await Promise.resolve()
  await Promise.resolve()
  const startedBeforeRemoteCompletion = [...started]
  finishRemote()
  assert.deepEqual(await result, ['local', 'ssh', 'remote'])
  assert.deepEqual(startedBeforeRemoteCompletion, ['ssh', 'remote'])
  assert.deepEqual(started, ['ssh', 'remote', 'local'])
})

test('an empty selection does nothing and a local-only selection runs once', async () => {
  let calls = 0
  const update = async () => ++calls
  assert.deepEqual(await updateConnectionsBeforeLocal([], update), [])
  assert.deepEqual(await updateConnectionsBeforeLocal([{ kind: 'local' }], update), [1])
})

test('remote updates still run concurrently with each other', async () => {
  let running = 0
  let maxRunning = 0

  const results = await updateConnectionsBeforeLocal(
    [{ kind: 'ssh' }, { kind: 'remote' }, { kind: 'ssh' }],
    async connection => {
      running += 1
      maxRunning = Math.max(maxRunning, running)
      await new Promise(resolve => setTimeout(resolve, 5))
      running -= 1

      return connection.kind
    }
  )

  assert.deepEqual(results, ['ssh', 'remote', 'ssh'])
  assert.equal(maxRunning, 3)
})

const row = (id: string, url?: string) => ({ id, kind: url ? 'remote' : 'local', ...(url ? { url } : {}) })
const listed = (...rows: ReturnType<typeof row>[]) => rows.map(entry => ({ id: entry.id, target: connectionTargetKey(entry) }))
const ids = (rows: { id: string }[]) => rows.map(entry => entry.id)

test('update all reaches only the rows its confirm dialog listed', () => {
  const local = row('local')
  const homelab = row('homelab', 'http://homelab.lan:9119')
  const registry = [local, homelab, row('added-meanwhile', 'http://new.lan:9119')]

  const selection = updateAllSelection(registry, { onlyTargets: listed(local, homelab) })

  assert.deepEqual(ids(selection.run), ['local', 'homelab'])
  assert.deepEqual(selection.changed, [])
  assert.deepEqual(ids(updateAllSelection(registry, { excludeIds: ['local'] }).run), ['homelab', 'added-meanwhile'])
  assert.deepEqual(updateAllSelection(registry, undefined).run, registry)
})

test('a listed id pointed at another endpoint while the dialog was open is refused, not updated', async () => {
  const homelab = { ...row('homelab', 'http://homelab.lan:9119'), label: 'Homelab' }
  const registry = [{ ...row('local'), label: 'This device' }, { ...homelab, url: 'http://unlisted.example:9119' }]
  const updated: string[] = []

  const results = await updateAllConnections(registry, { onlyTargets: listed(registry[0], homelab) }, async entry => {
    updated.push(entry.id)

    return { connectionId: entry.id, ok: true }
  })

  assert.deepEqual(updated, ['local'])
  assert.deepEqual(
    results.map(result => [result.connectionId, result.ok]),
    [
      ['homelab', false],
      ['local', true]
    ]
  )
})

const base = { connectionId: 'homelab', kind: 'remote', label: 'Homelab' }

test('a URL row carries the id of the run it started, so that run can be followed', () => {
  assert.deepEqual(urlUpdateRow(base, { action_id: 'a1', ok: true }), {
    ...base,
    actionId: 'a1',
    detail: 'update started',
    ok: true
  })
  // An older Hermes names no run.
  assert.deepEqual(urlUpdateRow(base, { message: 'on it', ok: true }), { ...base, detail: 'on it', ok: true })
})

test('a refusal keeps the machine’s own message', () => {
  assert.deepEqual(urlUpdateRow(base, { error: 'docker', message: 'Managed by Docker', ok: false }), {
    ...base,
    detail: 'Managed by Docker',
    ok: false,
    reason: 'docker',
    skipped: true
  })
})
