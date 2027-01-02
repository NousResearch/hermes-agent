/** Installs, updates and removes the agent Hermes Light can add. One job runs at a time. */
import fs from 'node:fs'

import { LOCAL_CONNECTION_ID } from '../connection-registry'
import { releaseTagVersion } from '../feature-flags'
import type { LocalChoice } from '../install-stamp'
import type { PayloadInfo } from '../payload-backend'

import { downloadAgent, downloadedBytes, keepOnlyDownload } from './download'
import { type AgentRelease, isNewerRelease, LocalAgentFailure, tagForVersion } from './release'
import {
  addBuild,
  type AgentBuild,
  type AgentRecord,
  buildKeys,
  discardBuild,
  discardOrphanedBytecode,
  discardPartials,
  downloadsDir,
  listBuilds,
  markBuild,
  readBuild,
  readPayload,
  readRecord,
  recordExists,
  writeRecord
} from './store'
import type { LocalAgentAction, LocalAgentError, LocalAgentState, LocalAgentStatus } from './types'
import { unpackAgent } from './unpack'

const RESERVE_BYTES = 512 * 1024 ** 2
const PROGRESS_EVERY_MS = 250
const LOOKUP_TTL_MS = 60_000

export interface LifecycleResult {
  /** `broken`: the helper gave no answer. */
  status: 'broken' | 'busy' | 'failed' | 'in-use' | 'ok'
  detail: string
}

export interface LocalAgentHost {
  root: string
  /** This app's release tag. */
  tag: string
  appImage?: string
  /** Where Python keeps the bytecode of this agent's builds. */
  bytecodeCache?: string
  findRelease: () => Promise<AgentRelease | null>
  releaseFor: (tag: string) => Promise<AgentRelease | null>
  /** Another install's agent: the folder holding its payload, '' for a source install, null for none. */
  findExisting: (skip?: readonly string[]) => Promise<null | string>
  hasSourceInstall: () => Promise<boolean>
  holdBorrowed: (dir: string) => Promise<boolean>
  /** Throws a LocalAgentFailure when this payload cannot read the saved data. */
  checkCompatible: (payload: PayloadInfo) => Promise<void>
  lifecycle: (payload: PayloadInfo, command: 'adopt' | 'retire') => Promise<LifecycleResult>
  /** For a store with no working build left to ask. */
  storeInUse: () => Promise<boolean>
  discardUnused: (key: string) => Promise<boolean>
  linkCli: (payload: PayloadInfo) => Promise<void> | void
  unlinkCli: () => Promise<void> | void
  freeBytes: (dir: string) => Promise<number>
  /** The remote Light opens now, or ''. */
  currentRemote: () => string
  /** Tells the rest of the app whether This device exists. */
  apply: (record: AgentRecord | null) => void
  added: () => void
  /** `fallback`: the remote that was in front when the agent was added. */
  removed: (fallback: string) => Promise<void>
  /** Keeps this app from starting the agent while it is being removed. */
  hold: (held: boolean) => void
  /** Drops what this app cached about the build it ran. */
  forget: () => void
  start: () => Promise<void>
  changed: (state: LocalAgentState) => void
  log: (line: string) => void
  retryDelaysMs?: readonly number[]
}

export const DAMAGED = 'The Hermes files on this computer are missing or damaged. Repair or remove them.'

function failureOf(error: unknown): { error: LocalAgentError; detail: string } {
  const detail = error instanceof Error ? error.message : String(error)

  if (error instanceof LocalAgentFailure) {
    return { error: error.code, detail }
  }

  const code = (error as NodeJS.ErrnoException | null)?.code

  return { error: code === 'ENOSPC' || code === 'EDQUOT' ? 'space' : 'failed', detail }
}

const sameDownload = (a: AgentRelease | null | undefined, b: AgentRelease) =>
  a?.sha256 === b.sha256 && a.size === b.size && a.unpackedSize === b.unpackedSize

export class LocalAgent {
  private record: AgentRecord | null
  private state: LocalAgentState
  private job: null | Promise<void> = null
  private preparingUpdate = false
  private cancel: AbortController | null = null
  private offer: null | { at: number; existing: null | string; release: AgentRelease | null } = null
  private looking: null | Promise<void> = null
  private maintenance: Promise<unknown> = Promise.resolve()
  private background: AbortController | null = null
  private settled: Promise<void> = Promise.resolve()
  private sourceLost = false
  /** The borrowed build that cannot read the saved data, with nothing to replace it. */
  private rejected: null | string = null
  /** Builds found usable since the borrowed one was chosen: every backend start asks for the payload. */
  private readonly usable = new Map<string, Promise<boolean>>()

  constructor(private readonly host: LocalAgentHost) {
    this.record = readRecord(host.root)

    if (this.record && this.record.borrowed === null) {
      this.takeStaged(this.record)
    }

    this.state = this.resting()
    host.apply(this.record)
  }

  private get version(): string {
    return releaseTagVersion(this.host.tag) ?? ''
  }

  private get owned(): boolean {
    return this.record !== null && this.record.borrowed === null
  }

  private save(record: AgentRecord | null): void {
    writeRecord(this.host.root, record)

    if (record?.borrowed !== this.record?.borrowed) {
      this.usable.clear()
    }

    this.record = record
    this.host.apply(record)
  }

  private resting(failure?: { error: LocalAgentError; detail: string }): LocalAgentState {
    const base = {
      size: null,
      installedSize: null,
      received: 0,
      borrowed: false,
      version: null,
      error: null,
      detail: null,
      ...failure
    }
    const { record, offer } = this

    if (record) {
      const borrowed = record.borrowed !== null
      const found = this.installed(record)

      return { ...base, status: found ? 'ready' : 'damaged', borrowed, version: found?.version ?? null }
    }

    if (offer && offer.existing !== null) {
      return { ...base, status: 'existing' }
    }

    const status: LocalAgentStatus = offer && !offer.release ? 'unavailable' : 'available'

    return {
      ...base,
      status,
      size: offer?.release?.size ?? null,
      installedSize: offer?.release?.unpackedSize ?? null
    }
  }

  private installed(record: AgentRecord): null | { version: null | string } {
    if (record.borrowed === null) {
      return readBuild(this.host.root, record.build)
    }

    if (record.borrowed === '') {
      return this.sourceLost ? null : { version: null }
    }

    const found = record.borrowed === this.rejected ? null : readPayload(record.borrowed)

    return found && { version: releaseTagVersion(found.stamp.tag) }
  }

  private publish(change: Partial<LocalAgentState>): void {
    this.state = { ...this.state, ...change }
    this.host.changed(this.state)
  }

  /** The payload to run, or null for a borrowed source install. */
  async payload(): Promise<PayloadInfo | null> {
    // A gateway service still pointed at the old build would start that one.
    await this.settled
    const { record } = this

    if (record?.borrowed) {
      await this.followBorrowed(record)
    }

    const now = this.record

    if (now?.borrowed === '') {
      return null
    }

    const found =
      !now || (now.borrowed !== null && now.borrowed === this.rejected)
        ? null
        : now.borrowed === null
          ? readBuild(this.host.root, now.build)
          : readPayload(now.borrowed)

    if (!found) {
      throw new Error(DAMAGED)
    }

    return found.payload
  }

  private async canRead(dir: string, payload: PayloadInfo): Promise<boolean> {
    try {
      await this.host.checkCompatible(payload)
    } catch (error) {
      const { error: code, detail } = failureOf(error)
      this.host.log(`[local-agent] ${dir}: ${detail}`)

      // Older installs have no such check.
      if (code === 'incompatible') {
        this.usable.delete(dir)

        return false
      }
    }

    return true
  }

  private usableNow(dir: string, payload: PayloadInfo): Promise<boolean> {
    let known = this.usable.get(dir)

    if (!known) {
      known = this.canRead(dir, payload)
      this.usable.set(dir, known)
    }

    return known
  }

  /** Another install's agent, unless it is known not to read the saved data. `previous`, the build in use,
   *  can outlive its AppImage and comes before a source install. */
  private async findUsable(previous?: string): Promise<null | string> {
    const refused: string[] = []

    for (;;) {
      let existing = await this.host.findExisting(refused)

      if (!existing && previous && !refused.includes(previous) && readPayload(previous)) {
        existing = previous
      }

      const found = existing ? readPayload(existing) : null

      if (!existing || !found) {
        return existing
      }

      if (await (previous ? this.usableNow(existing, found.payload) : this.canRead(existing, found.payload))) {
        return existing
      }

      refused.push(existing)
    }
  }

  /** The other app moves to a new folder when it updates. */
  private async followBorrowed(record: AgentRecord): Promise<void> {
    const dir = await this.findUsable(record.borrowed || '')

    if (this.record !== record) {
      return
    }

    this.rejected = dir === null ? record.borrowed : null

    if (dir === null) {
      if (!this.job && this.state.status === 'ready') {
        this.publish({ status: 'damaged' })
      }

      return
    }

    if (dir !== record.borrowed) {
      this.save({ ...record, borrowed: dir })
      this.host.forget()
    }

    if (dir) {
      await this.host.holdBorrowed(dir)
    }
  }

  lostSourceInstall(): void {
    if (this.record?.borrowed === '') {
      this.sourceLost = true

      if (!this.job && this.state.status === 'ready') {
        this.publish({ status: 'damaged' })
      }
    }
  }

  get ownsAgent(): boolean {
    return this.owned && this.state.status === 'ready'
  }

  async act(action: LocalAgentAction): Promise<LocalAgentState> {
    // A second window must not hold local starts or queue a change behind an update about to quit.
    if (this.preparingUpdate && (action === 'remove' || action === 'repair' || action === 'install')) {
      return { ...this.state, error: 'busy', detail: 'An app update is in progress.' }
    }

    const actions: Record<LocalAgentAction, () => Promise<void> | void> = {
      state: () => this.refresh(),
      install: () => this.install(false),
      repair: () => this.install(true),
      cancel: () => this.stopDownload(),
      remove: () => this.remove(),
      start: () => this.start()
    }
    await actions[action]()

    return this.state
  }

  private async refresh(): Promise<void> {
    if (this.job) {
      return
    }

    if (this.record) {
      const record = this.record

      if (record.borrowed === '') {
        const lost = !(await this.host.hasSourceInstall())

        if (this.record === record) {
          this.sourceLost = lost
        }
      } else if (record.borrowed) {
        await this.followBorrowed(record)
      }

      if (!this.job && this.resting().status !== this.state.status) {
        this.publish(this.resting())
      }

      return
    }

    if (this.offer && Date.now() - this.offer.at < LOOKUP_TTL_MS) {
      return
    }

    this.looking ??= this.look().finally(() => (this.looking = null))
    await this.looking
  }

  private async findOffer(): Promise<ReturnType<typeof failureOf> | undefined> {
    try {
      const existing = await this.findUsable()
      const release = existing === null ? await this.host.findRelease() : null
      this.offer = { at: Date.now(), existing, release }
    } catch (error) {
      const failure = failureOf(error)
      this.host.log(`[local-agent] lookup failed: ${failure.detail}`)

      return failure
    }
  }

  private async look(): Promise<void> {
    const failure = await this.findOffer()

    if (!this.job && !this.record) {
      this.publish(this.resting(failure))
    }
  }

  private run(status: LocalAgentStatus, work: () => Promise<void>): Promise<void> {
    this.publish({ status, error: null, detail: null, received: 0 })
    this.job = work()
      .then(
        () => {
          this.job = null
          this.publish(this.resting())
        },
        error => {
          const cancelled = this.cancel?.signal.aborted
          this.job = null
          const failure = cancelled ? undefined : failureOf(error)

          if (failure) {
            this.host.log(`[local-agent] ${status} failed: ${failure.detail}`)
          }

          this.publish(this.resting(failure))
        }
      )
      .finally(() => (this.cancel = null))

    return this.job
  }

  private install(repair: boolean): void {
    if (this.job || (this.state.status === 'ready' && !(repair && this.owned))) {
      return
    }

    this.cancel = new AbortController()
    const { signal } = this.cancel
    void this.run(this.state.status === 'existing' ? 'installing' : 'downloading', () => this.doInstall(signal))
  }

  private async doInstall(signal: AbortSignal): Promise<void> {
    const before = this.record
    const offered = this.offer
    const fallback = before ? before.fallback : this.host.currentRemote()
    const kept = () => (this.record ? { fallback: this.record.fallback, chosen: this.record.chosen } : { fallback })

    if (!before || before.borrowed !== null) {
      const existing = await this.findUsable()
      signal.throwIfAborted()

      if (existing !== null) {
        this.sourceLost = false
        this.rejected = null
        this.save({ ...kept(), build: '', borrowed: existing })
        this.host.forget()
        this.host.added()

        return
      }
    }

    const release = await this.host.findRelease()
    signal.throwIfAborted()
    this.offer = { at: Date.now(), existing: null, release }

    if (!release) {
      if (before) {
        throw new LocalAgentFailure('failed', 'This release has no agent to download')
      }

      return
    }

    // The user agreed to the sizes they were shown; any others are offered first.
    if (!before && !sameDownload(offered?.release, release)) {
      return
    }

    this.publish({ status: 'downloading', size: release.size, installedSize: release.unpackedSize })
    this.background?.abort()
    const unpacking = () => this.publish({ status: 'installing' })
    const build = await this.exclusive(async () => {
      const fetched = this.takeFetched(release)

      if (fetched) {
        unpacking()

        return fetched
      }

      return this.fetchBuild(release, { signal, staged: false, onProgress: this.progress(), onUnpack: unpacking })
    })
    this.save({ ...kept(), build: build.key, borrowed: null })
    this.host.forget()
    await this.host.linkCli(build.payload)
    this.host.added()
    void this.startSettling()
  }

  private takeFetched(release: AgentRelease): AgentBuild | undefined {
    const { appImage, root } = this.host
    const fetched = listBuilds(root).find(build => build.staged && build.tag === release.tag)

    if (fetched) {
      markBuild(fetched.dir, fetched.key, { staged: false, appImage })
    }

    return fetched
  }

  private progress(): (received: number) => void {
    let timer: NodeJS.Timeout | undefined

    return received => {
      this.state = { ...this.state, received }
      timer ??= setTimeout(() => {
        timer = undefined

        if (this.state.status === 'downloading') {
          this.host.changed(this.state)
        }
      }, PROGRESS_EVERY_MS).unref()
    }
  }

  private async stopDownload(): Promise<void> {
    if (this.job && this.state.status === 'downloading') {
      this.cancel?.abort()
      await this.job
    }
  }

  private async fetchBuild(
    release: AgentRelease,
    options: { signal: AbortSignal; staged: boolean; onProgress: (n: number) => void; onUnpack?: () => void }
  ): Promise<AgentBuild> {
    const { root } = this.host
    const downloads = downloadsDir(root)
    await fs.promises.mkdir(root, { recursive: true, mode: 0o700 })
    await discardPartials(root)
    await keepOnlyDownload(downloads, release)
    const needed = release.size - (await downloadedBytes(downloads, release)) + release.unpackedSize + RESERVE_BYTES
    const free = await this.host.freeBytes(root)

    if (free < needed) {
      throw new LocalAgentFailure('space', `Hermes needs ${needed} bytes free in ${root}, which has ${free}`)
    }

    const archive = await downloadAgent(downloads, release, { ...options, retryDelaysMs: this.host.retryDelaysMs })
    options.onUnpack?.()

    const build = await addBuild(root, {
      tag: release.tag,
      commit: release.commit,
      staged: options.staged,
      appImage: this.host.appImage,
      unpack: into => unpackAgent(archive, into),
      accept: payload => this.host.checkCompatible(payload)
    })
    await fs.promises.rm(downloads, { recursive: true, force: true })

    return build
  }

  private async remove(): Promise<void> {
    if (this.job || !this.record) {
      return
    }

    const record = this.record
    this.background?.abort()
    await this.run('removing', async () => {
      if (record.borrowed === null) {
        this.host.hold(true)

        try {
          await this.exclusive(() => this.retire())
          this.save(null)
        } finally {
          this.host.hold(false)
        }
      } else {
        this.save(null)
      }

      this.offer = null
      this.sourceLost = false
      this.rejected = null
      this.host.forget()
      try {
        await this.host.removed(record.fallback)
      } finally {
        await this.clearStore()
        // A failed lookup of what to offer next is not the removal's error.
        await this.findOffer()
      }
    })
  }

  private async retire(): Promise<void> {
    const { root } = this.host
    const helper = (this.record && readBuild(root, this.record.build)) ?? listBuilds(root)[0]
    const { detail, status }: LifecycleResult = helper
      ? await this.host.lifecycle(helper.payload, 'retire')
      : { detail: '', status: 'broken' }

    if (status === 'ok') {
      return
    }

    if (status !== 'broken') {
      throw new LocalAgentFailure(status, detail)
    }

    if (await this.host.storeInUse()) {
      throw new LocalAgentFailure('in-use', `Something still runs from ${root}. Repair Hermes first.`)
    }
  }

  private async clearStore(): Promise<void> {
    const { root } = this.host

    try {
      await this.host.unlinkCli()

      for (const key of buildKeys(root)) {
        await discardBuild(root, key)
      }

      await discardPartials(root)
      await fs.promises.rm(downloadsDir(root), { recursive: true, force: true })
      await this.dropBytecode()
    } catch (error) {
      // The agent is already gone for the user; the next launch finishes this.
      this.host.log(`[local-agent] could not delete its files: ${String(error)}`)
    }
  }

  private async dropBytecode(): Promise<void> {
    if (this.host.bytecodeCache) {
      await discardOrphanedBytecode(this.host.root, this.host.bytecodeCache)
    }
  }

  private async start(): Promise<void> {
    if (!this.record || this.state.status !== 'ready') {
      throw new Error('Hermes is not installed on this computer')
    }

    await this.host.start()
  }

  /** The user picked a primary in Light. A local primary is Light's own only while that was the last pick. */
  primaryChosen(id: string): void {
    const { record } = this

    if (!record) {
      return
    }

    if (id === LOCAL_CONNECTION_ID) {
      if (record.fallback) {
        this.save({ ...record, fallback: '' })
      }
    } else {
      // Preferences in force while the agent was primary stay in force.
      this.save({ ...record, fallback: id, chosen: record.fallback ? record.chosen : ['default', 'lastUsed'] })
    }
  }

  /** Runs a change of primary that needs the fallback gone, and puts it back if the change fails. */
  async withoutFallback(change: () => Promise<void>): Promise<void> {
    const fallback = this.record?.fallback
    this.primaryChosen(LOCAL_CONNECTION_ID)

    try {
      await change()
    } catch (error) {
      if (fallback && this.record && !this.record.fallback) {
        this.save({ ...this.record, fallback })
      }

      throw error
    }
  }

  chose(choice: LocalChoice): void {
    if (this.record?.fallback && !this.record.chosen?.includes(choice)) {
      this.save({ ...this.record, chosen: [...(this.record.chosen ?? []), choice] })
    }
  }

  private exclusive<T>(work: () => Promise<T>): Promise<T> {
    const next = this.maintenance.then(work)
    this.maintenance = next.catch(() => undefined)

    return next
  }

  /** Before the app updates: have the matching agent ready, or throw so that the working pair stays. */
  async prepareUpdate(version: string, onProgress: (percent: number) => void): Promise<void> {
    const tag = tagForVersion(version)

    if (this.job || this.preparingUpdate) {
      throw new Error('Hermes is being installed or removed on this computer. Try the update again afterwards.')
    }

    if (!tag || !this.owned) {
      return
    }

    this.preparingUpdate = true
    try {
      await this.exclusive(() => this.stage(tag, version, onProgress))
    } finally {
      this.preparingUpdate = false
    }
  }

  private async stage(
    tag: string,
    version: string,
    onProgress: (percent: number) => void,
    signal: AbortSignal = new AbortController().signal
  ): Promise<void> {
    const { root } = this.host
    const builds = listBuilds(root)

    // A staged build newer than the app is never taken, so it does not stand in for the app's own.
    const serves = (build: (typeof builds)[number]) =>
      build.staged ? build.version === version : !isNewerRelease(version, build.version)

    if (!this.owned || builds.some(serves)) {
      return
    }

    const release = await this.host.releaseFor(tag)

    if (!release) {
      // That release's agent was not published for this system. Holding the app back for it would strand every user.
      this.host.log(`[local-agent] ${tag} has no agent; keeping the installed one`)

      return
    }

    for (const build of builds.filter(entry => entry.staged)) {
      await discardBuild(root, build.key)
    }

    let shown = -1
    await this.fetchBuild(release, {
      signal,
      staged: true,
      onProgress: received => {
        const percent = Math.floor((received / release.size) * 100)

        if (percent !== shown) {
          shown = percent
          onProgress(percent)
        }
      }
    })
  }

  /** At launch, move to the build fetched for this version of the app. Never to an older one. */
  private takeStaged(record: AgentRecord): void {
    const { root, appImage } = this.host
    const current = readBuild(root, record.build)
    const next = listBuilds(root).find(
      build =>
        build.staged &&
        !isNewerRelease(build.version, this.version) &&
        (!current || isNewerRelease(build.version, current.version))
    )
    const chosen = next ?? current

    if (!chosen) {
      return
    }

    try {
      markBuild(chosen.dir, chosen.key, { staged: false, appImage })

      if (next) {
        this.record = { ...record, build: next.key }
        writeRecord(root, this.record)
        this.host.log(`[local-agent] moved to ${next.version}`)
      }
    } catch (error) {
      this.record = record
      this.host.log(`[local-agent] could not switch builds: ${String(error)}`)
    }
  }

  /** Move services and gateways onto the build in use, then drop the builds nothing uses. */
  private startSettling(): Promise<void> {
    let moved = () => undefined as void
    this.settled = new Promise(resolve => (moved = resolve))

    return this.settle(moved).finally(moved)
  }

  private settle(moved: () => void): Promise<void> {
    return this.exclusive(async () => {
      const { root } = this.host

      if (!this.record) {
        if (recordExists(root)) {
          this.host.log(`[local-agent] cannot read what is installed in ${root}; keeping its files`)

          return
        }

        // What an interrupted removal left. A partial download stays for the next try.
        for (const key of buildKeys(root)) {
          await this.host.discardUnused(key)
        }

        await discardPartials(root)
        await this.dropBytecode()

        return
      }

      const current = this.owned ? readBuild(root, this.record.build) : null

      if (!current) {
        return
      }

      await discardPartials(root)
      await this.dropBytecode()
      const old = buildKeys(root).filter(key => {
        const build = key === current.key ? null : readBuild(root, key)

        return key !== current.key && !(build?.staged && isNewerRelease(build.version, this.version))
      })

      if (old.length === 0) {
        return
      }

      await this.host.linkCli(current.payload)
      const result = await this.host.lifecycle(current.payload, 'adopt')

      if (result.status !== 'ok') {
        this.host.log(`[local-agent] could not move to ${current.version}: ${result.detail}`)

        return
      }

      moved()

      for (const key of old) {
        await this.host.discardUnused(key)
      }

      await this.dropBytecode()
    }).catch(error => this.host.log(`[local-agent] cleanup failed: ${String(error)}`))
  }

  /** An app that was updated by hand fetches its agent now and moves to it at the next launch. */
  async catchUp(): Promise<void> {
    await this.startSettling()

    // A damaged agent waits for the user's Repair.
    if (this.ownsAgent && !this.job) {
      const { signal } = (this.background = new AbortController())
      await this.exclusive(() => this.stage(this.host.tag, this.version, () => undefined, signal)).catch(error =>
        this.host.log(`[local-agent] could not fetch the agent of ${this.host.tag}: ${String(error)}`)
      )
      this.background = null
    }
  }
}
