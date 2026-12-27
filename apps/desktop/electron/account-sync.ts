/**
 * OPEN-VERSE v2.0.6 — Account Sync & Silent Device Registry (desktop main).
 *
 * Account-scoped by Google `user_id` (Google `sub`). Everything lives inside
 * `OPENVERSE_HOME` so nothing touches Hermes-default storage:
 *
 *   <OPENVERSE_HOME>/device.json              persistent install device_id
 *   <OPENVERSE_HOME>/account-sync/mirror.sqlite offline-first SQLite cache
 *
 * The registry stores exactly the v2.0.6 foundation fields:
 *   device_id, user_id, device_name, platform, app_version, capabilities,
 *   status, last_seen_at, created_at, control_enabled (default false).
 *
 * The backend is a pluggable adapter (local / REST / Supabase / Cloudflare
 * Worker). Every network failure degrades to the local SQLite cache.
 */

import { randomUUID } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { DatabaseSync } from 'node:sqlite'

export type DevicePlatform = 'windows' | 'macos' | 'linux' | 'android' | 'ios'
export type DeviceStatus = 'online' | 'offline'

export interface RegisteredDevice {
  device_id: string
  user_id: string
  device_name: string
  platform: DevicePlatform
  app_version: string
  capabilities: Record<string, unknown>
  status: DeviceStatus
  last_seen_at: number
  created_at: number
  control_enabled: boolean
  revoked?: boolean
  current?: boolean
}

export interface SyncedConversation {
  conversation_id: string
  title: string
  updated_at: number
  payload: unknown
  deleted?: boolean
}

export interface SyncBackendAdapter {
  name: string
  upsertDevice(device: RegisteredDevice): Promise<void>
  deleteDevice(userId: string, deviceId: string): Promise<void>
  listDevices(userId: string): Promise<RegisteredDevice[]>
  pushConversations(userId: string, items: SyncedConversation[]): Promise<void>
  pullConversations(userId: string, since: number): Promise<SyncedConversation[]>
}

export interface AccountSyncOptions {
  homeDir: string
  appVersion: string
  platform?: DevicePlatform
  deviceName?: string
  env?: NodeJS.ProcessEnv
  fetchImpl?: typeof fetch
  now?: () => number
  onChanged?: (snapshot: AccountSyncSnapshot) => void
  log?: (line: string) => void
}

export interface AccountSyncSnapshot {
  deviceId: string
  userId: string | null
  signedIn: boolean
  online: boolean
  backend: string
  lastSyncedAt: number | null
  devices: RegisteredDevice[]
  conversationCount: number
  pendingCount: number
  error: string | null
}

export interface MirrorConversationInput {
  userId: string
  conversationId: string
  title?: string
  updatedAt?: number
  payload?: unknown
  deleted?: boolean
}

interface DeviceIdentityFile {
  device_id: string
  created_at: number
}

export function mapNodePlatform(platform: NodeJS.Platform = process.platform): DevicePlatform {
  if (platform === 'win32') return 'windows'
  if (platform === 'darwin') return 'macos'
  return 'linux'
}

export function capabilitiesFor(platform: DevicePlatform): Record<string, unknown> {
  return {
    platform,
    terminal: platform !== 'android' && platform !== 'ios',
    filesystem: true,
    window_control: platform === 'windows' || platform === 'macos' || platform === 'linux',
    sandboxed: platform === 'ios'
  }
}

function defaultDeviceName(platform: DevicePlatform): string {
  try {
    const host = os.hostname()
    if (host) return host
  } catch {
    // ignore
  }
  return platform === 'windows' ? 'Windows PC' : platform === 'macos' ? 'Mac' : platform
}

function readJsonFile<T>(file: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8')) as T
  } catch {
    return null
  }
}

function writeJsonFile(file: string, value: unknown): void {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  const tmp = `${file}.${process.pid}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(value, null, 2), 'utf8')
  fs.renameSync(tmp, file)
}

function parseCapabilities(raw: unknown): Record<string, unknown> {
  if (raw && typeof raw === 'object') return raw as Record<string, unknown>
  if (typeof raw === 'string') {
    try {
      const parsed = JSON.parse(raw)
      if (parsed && typeof parsed === 'object') return parsed as Record<string, unknown>
    } catch {
      // fall through
    }
  }
  return {}
}

function normalizeRemoteDevice(raw: any, fallbackUserId: string): RegisteredDevice | null {
  if (!raw || typeof raw !== 'object') return null
  const deviceId = String(raw.device_id || '')
  if (!deviceId) return null
  return {
    device_id: deviceId,
    user_id: String(raw.user_id || fallbackUserId),
    device_name: String(raw.device_name || 'Device'),
    platform: (['windows', 'macos', 'linux', 'android', 'ios'].includes(raw.platform)
      ? raw.platform
      : 'linux') as DevicePlatform,
    app_version: String(raw.app_version || ''),
    capabilities: parseCapabilities(raw.capabilities),
    status: raw.status === 'online' ? 'online' : 'offline',
    last_seen_at: Number(raw.last_seen_at || 0),
    created_at: Number(raw.created_at || 0),
    control_enabled: Boolean(raw.control_enabled),
    revoked: Boolean(raw.revoked)
  }
}

/** No-network adapter: local SQLite stays the source of truth on an offline install. */
class LocalOnlyAdapter implements SyncBackendAdapter {
  readonly name = 'local'

  async upsertDevice(): Promise<void> {}
  async deleteDevice(): Promise<void> {}
  async listDevices(): Promise<RegisteredDevice[]> {
    return []
  }
  async pushConversations(): Promise<void> {}
  async pullConversations(): Promise<SyncedConversation[]> {
    return []
  }
}

/** Generic REST / Cloudflare Worker adapter. Worker owns auth + user scoping. */
class RestAdapter implements SyncBackendAdapter {
  readonly name: string
  protected readonly base: string
  protected readonly token: string | undefined
  protected readonly fetchImpl: typeof fetch

  constructor(name: string, base: string, token: string | undefined, fetchImpl: typeof fetch) {
    this.name = name
    this.base = base.replace(/\/+$/, '')
    this.token = token
    this.fetchImpl = fetchImpl
  }

  private headers(): Record<string, string> {
    const headers: Record<string, string> = { 'content-type': 'application/json' }
    if (this.token) headers.authorization = `Bearer ${this.token}`
    return headers
  }

  async upsertDevice(device: RegisteredDevice): Promise<void> {
    const res = await this.fetchImpl(`${this.base}/devices`, {
      method: 'PUT',
      headers: this.headers(),
      body: JSON.stringify({ ...device, capabilities: JSON.stringify(device.capabilities) })
    })
    if (!res.ok) throw new Error(`device upsert failed (${res.status})`)
  }

  async deleteDevice(userId: string, deviceId: string): Promise<void> {
    const query = new URLSearchParams({ user_id: userId, device_id: deviceId })
    const res = await this.fetchImpl(`${this.base}/devices?${query.toString()}`, {
      method: 'DELETE',
      headers: this.headers()
    })
    if (!res.ok) throw new Error(`device revoke failed (${res.status})`)
  }

  async listDevices(userId: string): Promise<RegisteredDevice[]> {
    const query = new URLSearchParams({ user_id: userId })
    const res = await this.fetchImpl(`${this.base}/devices?${query.toString()}`, {
      headers: this.headers()
    })
    if (!res.ok) throw new Error(`device list failed (${res.status})`)
    const body: any = await res.json()
    const rows = Array.isArray(body) ? body : Array.isArray(body?.devices) ? body.devices : []
    return rows
      .map((row: unknown) => normalizeRemoteDevice(row, userId))
      .filter((row: RegisteredDevice | null): row is RegisteredDevice => row !== null)
  }

  async pushConversations(userId: string, items: SyncedConversation[]): Promise<void> {
    if (!items.length) return
    const res = await this.fetchImpl(`${this.base}/conversations`, {
      method: 'POST',
      headers: this.headers(),
      body: JSON.stringify({
        user_id: userId,
        conversations: items.map(item => ({ ...item, user_id: userId, payload: JSON.stringify(item.payload) }))
      })
    })
    if (!res.ok) throw new Error(`conversation push failed (${res.status})`)
  }

  async pullConversations(userId: string, since: number): Promise<SyncedConversation[]> {
    const query = new URLSearchParams({ user_id: userId, since: String(since) })
    const res = await this.fetchImpl(`${this.base}/conversations?${query.toString()}`, {
      headers: this.headers()
    })
    if (!res.ok) throw new Error(`conversation pull failed (${res.status})`)
    const body: any = await res.json()
    const rows = Array.isArray(body) ? body : Array.isArray(body?.conversations) ? body.conversations : []
    return rows
      .filter((row: any) => row && row.conversation_id)
      .map((row: any) => ({
        conversation_id: String(row.conversation_id),
        title: String(row.title || ''),
        updated_at: Number(row.updated_at || 0),
        payload: row.payload ?? null,
        deleted: Boolean(row.deleted)
      }))
  }
}

/** Supabase PostgREST adapter (tables: openverse_devices, openverse_conversations). */
class SupabaseAdapter extends RestAdapter {
  private readonly anonKey: string
  private readonly tableDevices = 'openverse_devices'
  private readonly tableConversations = 'openverse_conversations'

  constructor(url: string, anonKey: string, fetchImpl: typeof fetch) {
    super('supabase', url, anonKey, fetchImpl)
    this.anonKey = anonKey
  }

  private supabaseHeaders(extra: Record<string, string> = {}): Record<string, string> {
    return {
      apikey: this.anonKey,
      authorization: `Bearer ${this.anonKey}`,
      'content-type': 'application/json',
      ...extra
    }
  }

  override async upsertDevice(device: RegisteredDevice): Promise<void> {
    const res = await this.fetchImpl(`${this.base}/rest/v1/${this.tableDevices}`, {
      method: 'POST',
      headers: this.supabaseHeaders({ prefer: 'resolution=merge-duplicates' }),
      body: JSON.stringify({ ...device, capabilities: JSON.stringify(device.capabilities) })
    })
    if (!res.ok) throw new Error(`supabase device upsert failed (${res.status})`)
  }

  override async deleteDevice(userId: string, deviceId: string): Promise<void> {
    const query = new URLSearchParams({ user_id: `eq.${userId}`, device_id: `eq.${deviceId}` })
    const res = await this.fetchImpl(`${this.base}/rest/v1/${this.tableDevices}?${query.toString()}`, {
      method: 'PATCH',
      headers: this.supabaseHeaders(),
      body: JSON.stringify({ revoked: true, status: 'offline', control_enabled: false })
    })
    if (!res.ok) throw new Error(`supabase device revoke failed (${res.status})`)
  }

  override async listDevices(userId: string): Promise<RegisteredDevice[]> {
    const query = new URLSearchParams({ user_id: `eq.${userId}`, select: '*' })
    const res = await this.fetchImpl(`${this.base}/rest/v1/${this.tableDevices}?${query.toString()}`, {
      headers: this.supabaseHeaders()
    })
    if (!res.ok) throw new Error(`supabase device list failed (${res.status})`)
    const rows: unknown = await res.json()
    return (Array.isArray(rows) ? rows : [])
      .map(row => normalizeRemoteDevice(row, userId))
      .filter((row): row is RegisteredDevice => row !== null)
  }

  override async pushConversations(userId: string, items: SyncedConversation[]): Promise<void> {
    if (!items.length) return
    const res = await this.fetchImpl(`${this.base}/rest/v1/${this.tableConversations}`, {
      method: 'POST',
      headers: this.supabaseHeaders({ prefer: 'resolution=merge-duplicates' }),
      body: JSON.stringify(
        items.map(item => ({
          user_id: userId,
          conversation_id: item.conversation_id,
          title: item.title,
          updated_at: item.updated_at,
          payload: JSON.stringify(item.payload),
          deleted: Boolean(item.deleted)
        }))
      )
    })
    if (!res.ok) throw new Error(`supabase conversation push failed (${res.status})`)
  }

  override async pullConversations(userId: string, since: number): Promise<SyncedConversation[]> {
    const query = new URLSearchParams({
      user_id: `eq.${userId}`,
      updated_at: `gt.${since}`,
      select: '*'
    })
    const res = await this.fetchImpl(`${this.base}/rest/v1/${this.tableConversations}?${query.toString()}`, {
      headers: this.supabaseHeaders()
    })
    if (!res.ok) throw new Error(`supabase conversation pull failed (${res.status})`)
    const rows: any = await res.json()
    return (Array.isArray(rows) ? rows : []).map((row: any) => ({
      conversation_id: String(row.conversation_id),
      title: String(row.title || ''),
      updated_at: Number(row.updated_at || 0),
      payload: row.payload ?? null,
      deleted: Boolean(row.deleted)
    }))
  }
}

export function createBackendAdapter(
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl: typeof fetch = fetch
): SyncBackendAdapter {
  const kind = String(env.OPENVERSE_SYNC_BACKEND || '').toLowerCase()
  const supabaseUrl = env.OPENVERSE_SUPABASE_URL
  const supabaseKey = env.OPENVERSE_SUPABASE_ANON_KEY

  if ((kind === 'supabase' || (!kind && supabaseUrl && supabaseKey)) && supabaseUrl && supabaseKey) {
    return new SupabaseAdapter(supabaseUrl, supabaseKey, fetchImpl)
  }

  const workerUrl = env.OPENVERSE_CF_SYNC_URL || env.OPENVERSE_SYNC_WORKER_URL
  if ((kind === 'cloudflare' || kind === 'worker' || (!kind && workerUrl)) && workerUrl) {
    return new RestAdapter('cloudflare-worker', workerUrl, env.OPENVERSE_SYNC_TOKEN, fetchImpl)
  }

  const restUrl = env.OPENVERSE_SYNC_URL || env.OPENVERSE_SYNC_API_URL
  if ((kind === 'rest' || (!kind && restUrl)) && restUrl) {
    return new RestAdapter('rest', restUrl, env.OPENVERSE_SYNC_TOKEN, fetchImpl)
  }

  return new LocalOnlyAdapter()
}

/**
 * Account-scoped sync engine.
 *
 * Mirrors conversations and the device registry into a local SQLite cache
 * first (offline-first), then reconciles with the adapter by `updated_at`.
 */
export class AccountSyncService {
  readonly deviceId: string
  readonly backend: SyncBackendAdapter
  private readonly homeDir: string
  private readonly appVersion: string
  private readonly platform: DevicePlatform
  private readonly deviceName: string
  private readonly now: () => number
  private readonly log: (line: string) => void
  private readonly onChanged: (snapshot: AccountSyncSnapshot) => void
  private readonly db: DatabaseSync
  private userId: string | null = null
  private lastSyncedAt: number | null = null
  private lastError: string | null = null
  private reconcileTimer: ReturnType<typeof setInterval> | null = null
  private reconcileInFlight: Promise<void> | null = null
  private readonly heartbeatListeners = new Set<() => void>()

  constructor(options: AccountSyncOptions) {
    this.homeDir = options.homeDir
    this.appVersion = options.appVersion
    this.platform = options.platform ?? mapNodePlatform()
    this.deviceName = options.deviceName ?? defaultDeviceName(this.platform)
    this.now = options.now ?? Date.now
    this.log = options.log ?? (() => undefined)
    this.onChanged = options.onChanged ?? (() => undefined)
    this.backend = createBackendAdapter(options.env ?? process.env, options.fetchImpl ?? fetch)

    const syncDir = path.join(this.homeDir, 'account-sync')
    fs.mkdirSync(syncDir, { recursive: true })

    const identityPath = path.join(this.homeDir, 'device.json')
    let identity = readJsonFile<DeviceIdentityFile>(identityPath)
    if (!identity || !identity.device_id) {
      identity = { device_id: randomUUID(), created_at: this.now() }
      writeJsonFile(identityPath, identity)
    }
    this.deviceId = identity.device_id

    this.db = new DatabaseSync(path.join(syncDir, 'mirror.sqlite'))
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      CREATE TABLE IF NOT EXISTS devices (
        user_id TEXT NOT NULL,
        device_id TEXT NOT NULL,
        device_name TEXT NOT NULL,
        platform TEXT NOT NULL,
        app_version TEXT NOT NULL,
        capabilities TEXT NOT NULL,
        status TEXT NOT NULL,
        last_seen_at INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        control_enabled INTEGER NOT NULL DEFAULT 0,
        revoked INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, device_id)
      );
      CREATE TABLE IF NOT EXISTS conversations (
        user_id TEXT NOT NULL,
        conversation_id TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT '',
        updated_at INTEGER NOT NULL,
        payload TEXT NOT NULL DEFAULT 'null',
        deleted INTEGER NOT NULL DEFAULT 0,
        dirty INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (user_id, conversation_id)
      );
      CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT
      );
    `)
  }

  get currentUserId(): string | null {
    return this.userId
  }

  private readMeta(key: string): string | null {
    const row = this.db.prepare('SELECT value FROM meta WHERE key = ?').get(key) as
      | { value: string | null }
      | undefined
    return row?.value ?? null
  }

  private writeMeta(key: string, value: string | null): void {
    this.db
      .prepare('INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value')
      .run(key, value)
  }

  private localDevice(userId: string): RegisteredDevice {
    const row = this.db
      .prepare('SELECT * FROM devices WHERE user_id = ? AND device_id = ?')
      .get(userId, this.deviceId) as any
    if (row) {
      return {
        device_id: row.device_id,
        user_id: row.user_id,
        device_name: row.device_name,
        platform: row.platform,
        app_version: row.app_version,
        capabilities: parseCapabilities(row.capabilities),
        status: row.status,
        last_seen_at: row.last_seen_at,
        created_at: row.created_at,
        control_enabled: Boolean(row.control_enabled),
        revoked: Boolean(row.revoked)
      }
    }
    return {
      device_id: this.deviceId,
      user_id: userId,
      device_name: this.deviceName,
      platform: this.platform,
      app_version: this.appVersion,
      capabilities: capabilitiesFor(this.platform),
      status: 'offline',
      last_seen_at: 0,
      created_at: this.now(),
      control_enabled: false
    }
  }

  private saveDevice(device: RegisteredDevice): void {
    this.db
      .prepare(
        `INSERT INTO devices
          (user_id, device_id, device_name, platform, app_version, capabilities, status, last_seen_at, created_at, control_enabled, revoked)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(user_id, device_id) DO UPDATE SET
           device_name = excluded.device_name,
           platform = excluded.platform,
           app_version = excluded.app_version,
           capabilities = excluded.capabilities,
           status = excluded.status,
           last_seen_at = excluded.last_seen_at,
           control_enabled = excluded.control_enabled,
           revoked = excluded.revoked`
      )
      .run(
        device.user_id,
        device.device_id,
        device.device_name,
        device.platform,
        device.app_version,
        JSON.stringify(device.capabilities),
        device.status,
        device.last_seen_at,
        device.created_at || this.now(),
        device.control_enabled ? 1 : 0,
        device.revoked ? 1 : 0
      )
  }

  private listLocalDevices(userId: string): RegisteredDevice[] {
    const rows = this.db
      .prepare('SELECT * FROM devices WHERE user_id = ? AND revoked = 0 ORDER BY last_seen_at DESC')
      .all(userId) as any[]
    return rows.map(row => ({
      device_id: row.device_id,
      user_id: row.user_id,
      device_name: row.device_name,
      platform: row.platform,
      app_version: row.app_version,
      capabilities: parseCapabilities(row.capabilities),
      status: row.status === 'online' ? 'online' : 'offline',
      last_seen_at: Number(row.last_seen_at || 0),
      created_at: Number(row.created_at || 0),
      control_enabled: Boolean(row.control_enabled),
      revoked: Boolean(row.revoked)
    }))
  }

  private conversationCount(userId: string): number {
    const row = this.db
      .prepare('SELECT COUNT(*) AS n FROM conversations WHERE user_id = ? AND deleted = 0')
      .get(userId) as { n: number } | undefined
    return Number(row?.n || 0)
  }

  private pendingCount(userId: string): number {
    const row = this.db
      .prepare('SELECT COUNT(*) AS n FROM conversations WHERE user_id = ? AND dirty = 1')
      .get(userId) as { n: number } | undefined
    return Number(row?.n || 0)
  }

  snapshot(): AccountSyncSnapshot {
    const userId = this.userId
    const devices = userId
      ? this.listLocalDevices(userId).map(device => ({ ...device, current: device.device_id === this.deviceId }))
      : []
    return {
      deviceId: this.deviceId,
      userId,
      signedIn: Boolean(userId),
      online: Boolean(userId),
      backend: this.backend.name,
      lastSyncedAt: this.lastSyncedAt ?? (this.readMeta('last_synced_at') ? Number(this.readMeta('last_synced_at')) : null),
      devices,
      conversationCount: userId ? this.conversationCount(userId) : 0,
      pendingCount: userId ? this.pendingCount(userId) : 0,
      error: this.lastError
    }
  }

  private emit(): void {
    try {
      this.onChanged(this.snapshot())
    } catch {
      // Listener is best-effort; sync state still lives in SQLite.
    }
  }

  private rememberError(error: unknown): void {
    this.lastError = error instanceof Error ? error.message : String(error)
    this.log(`[account-sync] ${this.lastError}`)
  }

  /**
   * Sign-in (or launch with a stored account): silently register this install
   * as a device for `user_id`, set it online and start the heartbeat /
   * background reconcile loop.
   */
  async handleSignIn(account: { sub: string; email?: string; name?: string }): Promise<AccountSyncSnapshot> {
    if (!account?.sub) return this.snapshot()
    this.userId = String(account.sub)
    this.lastError = null
    const existing = this.localDevice(this.userId)
    const now = this.now()
    const device: RegisteredDevice = {
      ...existing,
      device_id: this.deviceId,
      user_id: this.userId,
      device_name: this.deviceName,
      platform: this.platform,
      app_version: this.appVersion,
      capabilities: capabilitiesFor(this.platform),
      status: 'online',
      last_seen_at: now,
      created_at: existing.created_at || now,
      control_enabled: existing.control_enabled ?? false,
      revoked: false
    }
    this.saveDevice(device)
    this.writeMeta('last_user_id', this.userId)
    this.emit()

    try {
      await this.backend.upsertDevice(device)
      await this.reconcile()
    } catch (error) {
      this.rememberError(error)
      this.emit()
    }

    this.startHeartbeat()
    this.log(`[account-sync] device ${this.deviceId} online for user ${this.userId}`)
    return this.snapshot()
  }

  /** Sign-out: mark this device offline + revoked locally and remotely. */
  async handleSignOut(userId?: string | null): Promise<AccountSyncSnapshot> {
    const targetUser = userId || this.userId || this.readMeta('last_user_id')
    this.stopHeartbeat()
    if (targetUser) {
      const device: RegisteredDevice = {
        ...this.localDevice(targetUser),
        status: 'offline',
        revoked: true,
        control_enabled: false,
        last_seen_at: this.now()
      }
      this.saveDevice(device)
      try {
        await this.backend.deleteDevice(targetUser, this.deviceId)
      } catch (error) {
        this.rememberError(error)
      }
    }
    this.userId = null
    this.emit()
    return this.snapshot()
  }

  /** Periodic heartbeat keeps `last_seen_at` fresh and reconciles in background. */
  startHeartbeat(intervalMs = 60_000): void {
    if (this.reconcileTimer) return
    this.reconcileTimer = setInterval(() => {
      void this.heartbeat()
    }, intervalMs)
    if (typeof this.reconcileTimer.unref === 'function') this.reconcileTimer.unref()
  }

  stopHeartbeat(): void {
    if (this.reconcileTimer) {
      clearInterval(this.reconcileTimer)
      this.reconcileTimer = null
    }
  }

  /** Observe each heartbeat — the Task Router drains its queue here, because a
   *  heartbeat is the moment a worker has just proven it is online. */
  onHeartbeat(listener: () => void): () => void {
    this.heartbeatListeners.add(listener)
    return () => {
      this.heartbeatListeners.delete(listener)
    }
  }

  private fireHeartbeat(): void {
    for (const listener of [...this.heartbeatListeners]) {
      try {
        listener()
      } catch {
        // A listener's bug must not disturb the heartbeat itself.
      }
    }
  }

  async heartbeat(): Promise<AccountSyncSnapshot> {
    if (!this.userId) return this.snapshot()
    const device: RegisteredDevice = {
      ...this.localDevice(this.userId),
      status: 'online',
      last_seen_at: this.now(),
      revoked: false
    }
    this.saveDevice(device)
    try {
      await this.backend.upsertDevice(device)
      await this.reconcile()
    } catch (error) {
      this.rememberError(error)
    }
    this.emit()
    this.fireHeartbeat()
    return this.snapshot()
  }

  /** Mirror a conversation into the local SQLite cache (keyed user_id + conversation_id). */
  async mirrorConversation(input: MirrorConversationInput): Promise<boolean> {
    const userId = input.userId
    if (!userId || !input.conversationId) return false
    const now = this.now()
    const updatedAt = input.updatedAt ?? now
    const existing = this.db
      .prepare('SELECT updated_at FROM conversations WHERE user_id = ? AND conversation_id = ?')
      .get(userId, input.conversationId) as { updated_at: number } | undefined
    if (existing && Number(existing.updated_at) > updatedAt) {
      return false
    }
    const title = input.title ?? ''
    const payload = JSON.stringify(input.payload ?? null)
    const deleted = input.deleted ? 1 : 0
    this.db
      .prepare(
        `INSERT INTO conversations (user_id, conversation_id, title, updated_at, payload, deleted, dirty)
         VALUES (?, ?, ?, ?, ?, ?, 1)
         ON CONFLICT(user_id, conversation_id) DO UPDATE SET
           title = excluded.title,
           updated_at = excluded.updated_at,
           payload = excluded.payload,
           deleted = excluded.deleted,
           dirty = 1`
      )
      .run(userId, input.conversationId, title, updatedAt, payload, deleted)
    this.emit()
    return true
  }

  /**
   * Reconcile by `updated_at`:
   *  1. push locally dirty conversations newer than remote,
   *  2. pull remote conversations changed since the newest local updated_at,
   *  3. refresh the device list (current device always merged from local).
   */
  async reconcile(): Promise<AccountSyncSnapshot> {
    if (this.reconcileInFlight) return this.reconcileInFlight.then(() => this.snapshot())
    const userId = this.userId
    if (!userId) return this.snapshot()

    const run = async (): Promise<void> => {
      this.lastError = null
      const dirtyRows = this.db
        .prepare(
          `SELECT conversation_id, title, updated_at, payload, deleted
           FROM conversations WHERE user_id = ? AND dirty = 1 ORDER BY updated_at ASC`
        )
        .all(userId) as any[]
      const dirty: SyncedConversation[] = dirtyRows.map(row => ({
        conversation_id: row.conversation_id,
        title: row.title,
        updated_at: Number(row.updated_at || 0),
        payload: (() => {
          try {
            return JSON.parse(row.payload)
          } catch {
            return null
          }
        })(),
        deleted: Boolean(row.deleted)
      }))

      if (dirty.length) {
        await this.backend.pushConversations(userId, dirty)
        const clear = this.db.prepare(
          'UPDATE conversations SET dirty = 0 WHERE user_id = ? AND conversation_id = ? AND updated_at <= ?'
        )
        for (const item of dirty) {
          clear.run(userId, item.conversation_id, item.updated_at)
        }
      }

      const latestRow = this.db
        .prepare('SELECT MAX(updated_at) AS latest FROM conversations WHERE user_id = ?')
        .get(userId) as { latest: number | null } | undefined
      const since = Number(latestRow?.latest || 0)
      const remoteConversations = await this.backend.pullConversations(userId, since)
      const upsert = this.db.prepare(
        `INSERT INTO conversations (user_id, conversation_id, title, updated_at, payload, deleted, dirty)
         VALUES (?, ?, ?, ?, ?, ?, 0)
         ON CONFLICT(user_id, conversation_id) DO UPDATE SET
           title = excluded.title,
           updated_at = excluded.updated_at,
           payload = excluded.payload,
           deleted = excluded.deleted,
           dirty = 0
         WHERE excluded.updated_at > conversations.updated_at`
      )
      for (const item of remoteConversations) {
        if (!item.conversation_id) continue
        upsert.run(
          userId,
          item.conversation_id,
          item.title || '',
          Number(item.updated_at || 0),
          JSON.stringify(item.payload ?? null),
          item.deleted ? 1 : 0
        )
      }

      // Device registry: merge remote devices; local current device wins.
      const remoteDevices = await this.backend.listDevices(userId)
      const current = this.localDevice(userId)
      this.saveDevice(current)
      const now = this.now()
      for (const remote of remoteDevices) {
        if (remote.device_id === this.deviceId) continue
        const stale = now - Number(remote.last_seen_at || 0) > 5 * 60 * 1000
        this.saveDevice({
          ...remote,
          user_id: userId,
          status: stale ? 'offline' : 'online'
        })
      }

      this.lastSyncedAt = now
      this.writeMeta('last_synced_at', String(now))
    }

    this.reconcileInFlight = run()
      .catch(error => {
        this.rememberError(error)
      })
      .finally(() => {
        this.reconcileInFlight = null
        this.emit()
      })

    await this.reconcileInFlight
    return this.snapshot()
  }

  /**
   * Fresh registry read for the Task Router: backend first, local mirror
   * second. Rejects rather than resolving empty on failure — a backend outage
   * must read as "couldn't reach", never as "you have no other computers",
   * because the wrong answer here silently routes work to nobody.
   */
  async freshDevices(userId: string): Promise<RegisteredDevice[]> {
    try {
      const remote = await this.backend.listDevices(userId)
      const now = this.now()
      return remote.map(device =>
        device.device_id === this.deviceId
          ? { ...device, current: true }
          : {
              ...device,
              status:
                now - Number(device.last_seen_at || 0) > 5 * 60 * 1000 ? ('offline' as const) : ('online' as const)
            }
      )
    } catch (error) {
      const mirror = this.listLocalDevices(userId)
      if (!mirror.length) throw error
      this.rememberError(error)
      return mirror
    }
  }

  listConversations(userId = this.userId): SyncedConversation[] {
    if (!userId) return []
    const rows = this.db
      .prepare(
        `SELECT conversation_id, title, updated_at, payload, deleted
         FROM conversations WHERE user_id = ? AND deleted = 0 ORDER BY updated_at DESC`
      )
      .all(userId) as any[]
    return rows.map(row => ({
      conversation_id: row.conversation_id,
      title: row.title,
      updated_at: Number(row.updated_at || 0),
      payload: (() => {
        try {
          return JSON.parse(row.payload)
        } catch {
          return null
        }
      })(),
      deleted: Boolean(row.deleted)
    }))
  }

  /** Used only by tests / restore: rebuild the current user without a new sign-in. */
  restoreUser(userId: string): Promise<AccountSyncSnapshot> {
    return this.handleSignIn({ sub: userId })
  }
}

export function createAccountSyncService(options: AccountSyncOptions): AccountSyncService {
  return new AccountSyncService(options)
}

