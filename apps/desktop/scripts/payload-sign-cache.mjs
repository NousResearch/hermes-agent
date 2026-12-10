import { createHash } from 'node:crypto'
import { execFile } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { promisify } from 'node:util'
import { readSecurityDirectoryFromBuffer } from './sanitize-pe-signatures.mjs'

const exec = promisify(execFile)
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')
const ZERO_4 = Buffer.alloc(4)
const ZERO_8 = Buffer.alloc(8)
const HASH_CONCURRENCY = Math.min(Math.max(os.availableParallelism?.() ?? 4, 4), 16)

async function mapWithConcurrency(items, concurrency, fn) {
  if (!items.length) return []
  const results = new Array(items.length)
  let next = 0
  const workerCount = Math.min(concurrency, items.length)
  await Promise.all(Array.from({ length: workerCount }, async () => {
    while (next < items.length) {
      const index = next++
      results[index] = await fn(items[index], index)
    }
  }))
  return results
}

// Only checksum, security-directory entry and a trailing certificate can change.
// Keep every other byte, including overlays. Unknown layouts are not cacheable.
export function peContentHashFromBuffer(bytes) {
  const entry = readSecurityDirectoryFromBuffer(bytes)
  if (!entry) return null
  const pe = bytes.readUInt32LE(0x3c)
  const checksum = pe + 24 + 64
  if (checksum + 4 > entry.offsetInFile) return null
  let end = bytes.length
  if (entry.certSize || entry.certOffset) {
    if (!entry.certSize || entry.certOffset < entry.offsetInFile + 8 ||
        entry.certOffset % 8 || entry.certOffset + entry.certSize !== bytes.length) return null
    end = entry.certOffset
  } else if (entry.offsetInFile + 8 > end) {
    return null
  }
  const hash = createHash('sha256')
  hash.update(bytes.subarray(0, checksum))
  hash.update(ZERO_4)
  hash.update(bytes.subarray(checksum + 4, entry.offsetInFile))
  hash.update(ZERO_8)
  hash.update(bytes.subarray(entry.offsetInFile + 8, end))
  // Signing aligns the certificate table to eight bytes.
  hash.update(Buffer.alloc((8 - end % 8) % 8))
  return hash.digest('hex')
}

export function peContentHash(file) {
  return peContentHashFromBuffer(fs.readFileSync(file))
}

export async function hashPeFile(file) {
  const bytes = await fs.promises.readFile(file)
  const content = peContentHashFromBuffer(bytes)
  return { content, fileHash: content ? sha256(bytes) : null }
}

export async function verifySignedPayloads(files, publisher, signtool = '') {
  if (!files.length) return new Set()
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'verify-signatures-'))
  try {
    const manifest = path.join(temp, 'files.json')
    fs.writeFileSync(manifest, JSON.stringify(files.map(file => ({ path: file, publisher }))))
    const { stdout } = await exec('powershell.exe', [
      '-NoProfile', '-NonInteractive', '-File',
      path.join(import.meta.dirname, 'verify-signed-payloads.ps1'), manifest,
      ...(signtool ? ['-SignTool', signtool] : [])
    ], { windowsHide: true, timeout: 600000, maxBuffer: 4 * 1024 * 1024 })
    const results = JSON.parse(stdout.replace(/^\uFEFF/, ''))
    if (!Array.isArray(results) || results.length !== files.length ||
        results.some((r, i) => r.path !== files[i] || typeof r.valid !== 'boolean')) {
      throw new Error('Invalid Authenticode verification response')
    }
    return new Set(results.filter(r => r.valid).map(r => r.path))
  } finally {
    fs.rmSync(temp, { recursive: true, force: true })
  }
}

export function createPayloadSignCache({ root, env, signtool, dlib, timestampUrl, verify = verifySignedPayloads }) {
  const publisher = env.AZURE_SIGN_PUBLISHER
  if (!root || !publisher) return null
  const policy = sha256(JSON.stringify({
    schema: 1, endpoint: env.AZURE_SIGN_ENDPOINT, account: env.AZURE_SIGN_ACCOUNT,
    profile: env.AZURE_SIGN_PROFILE, publisher, timestampUrl,
    digest: 'SHA256', timestampDigest: 'SHA256',
    signtool: sha256(fs.readFileSync(signtool)), dlib: sha256(fs.readFileSync(dlib))
  }))
  const directory = path.join(root, policy)
  const entryPath = key => path.join(directory, key)
  return {
    async prepare(files) {
      const hashed = await mapWithConcurrency(files, HASH_CONCURRENCY, hashPeFile)
      const groups = new Map()
      const uncached = []
      for (let i = 0; i < files.length; i++) {
        const file = files[i]
        const { content, fileHash } = hashed[i]
        if (!content || !fileHash) { uncached.push(file); continue }
        if (groups.has(fileHash)) groups.get(fileHash).files.push(file)
        else groups.set(fileHash, { key: fileHash, content, files: [file] })
      }
      const groupList = [...groups.values()]
      const checked = await mapWithConcurrency(groupList, HASH_CONCURRENCY, async group => {
        const entry = entryPath(group.key)
        if (!fs.existsSync(entry)) return null
        try {
          const receipt = JSON.parse(await fs.promises.readFile(path.join(entry, 'receipt.json'), 'utf8'))
          const binary = path.join(entry, 'signed.exe')
          const { content, fileHash } = await hashPeFile(binary)
          if (receipt.signedHash !== fileHash || content !== group.content) {
            throw new Error('Cache content mismatch')
          }
          return { group, binary }
        } catch {
          fs.rmSync(entry, { recursive: true, force: true })
          return null
        }
      })
      const candidates = checked.filter(Boolean)
      const valid = await verify(candidates.map(c => c.binary), publisher, signtool)
      let restored = 0
      const copies = []
      for (const { group, binary } of candidates) {
        if (!valid.has(binary)) {
          fs.rmSync(entryPath(group.key), { recursive: true, force: true })
          continue
        }
        for (const file of group.files) copies.push([binary, file])
        restored += group.files.length
        groups.delete(group.key)
      }
      await mapWithConcurrency(copies, HASH_CONCURRENCY, ([src, dest]) => fs.promises.copyFile(src, dest))
      const pending = [...groups.values()]
      return {
        files: [...uncached, ...pending.map(g => g.files[0])],
        pending, uncached, restored,
        duplicates: pending.reduce((n, g) => n + g.files.length - 1, 0)
      }
    },
    async publish(plan) {
      const uncached = plan.uncached ?? []
      const files = [...uncached, ...plan.pending.map(g => g.files[0])]
      const valid = await verify(files, publisher, signtool)
      for (const file of uncached) {
        if (!valid.has(file)) {
          throw new Error(`Signed payload failed verification: ${file}`)
        }
      }
      for (const group of plan.pending) {
        const file = group.files[0]
        const signed = await fs.promises.readFile(file)
        if (!valid.has(file) || peContentHashFromBuffer(signed) !== group.content) {
          throw new Error(`Signed payload failed verification: ${file}`)
        }
        fs.mkdirSync(directory, { recursive: true })
        const temp = fs.mkdtempSync(path.join(directory, '.tmp-'))
        try {
          fs.writeFileSync(path.join(temp, 'signed.exe'), signed)
          fs.writeFileSync(path.join(temp, 'receipt.json'), JSON.stringify({ signedHash: sha256(signed) }))
          const dest = entryPath(group.key)
          // A complete entry appears in one rename, never a half-written pair.
          if (!fs.existsSync(dest)) fs.renameSync(temp, dest)
        } finally {
          fs.rmSync(temp, { recursive: true, force: true })
        }
        for (const duplicate of group.files.slice(1)) fs.copyFileSync(file, duplicate)
      }
    }
  }
}
