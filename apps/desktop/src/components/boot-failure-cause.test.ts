import { describe, expect, it } from 'vitest'

import { classifyLocalBootFailure, localBootFailureCopy } from './boot-failure-cause'

const CAUSES = {
  diskFull: 'disk full copy',
  exitedEarly: 'exited early copy',
  installMissing: 'install missing copy',
  permission: 'permission copy',
  portInUse: 'port copy',
  savedState: 'saved state copy',
  storageCorrupt: 'storage corrupt copy',
  timedOut: 'timed out copy'
}

// The red box on the boot-failure overlay must lead with ONE plain sentence;
// exit codes, millisecond values and Python tracebacks belong under Details.
describe('local boot failure classification', () => {
  it('classifies the raw main-process failures into plain causes', () => {
    expect(
      classifyLocalBootFailure(
        'Hermes backend exited before it became ready (1).\nRecent backend output:\nTraceback (most recent call last):\n  File "x.py"'
      )
    ).toBe('exitedEarly')
    expect(classifyLocalBootFailure('Timed out connecting to Hermes backend after 45000ms')).toBe('timedOut')
    expect(classifyLocalBootFailure("EACCES: permission denied, open '/home/x/.hermes/state.db'")).toBe('permission')
    expect(classifyLocalBootFailure('OSError: [Errno 28] No space left on device')).toBe('diskFull')
    expect(classifyLocalBootFailure('listen EADDRINUSE: address already in use 127.0.0.1:9191')).toBe('portInUse')
    expect(classifyLocalBootFailure(null)).toBeNull()
  })

  // Its own data folder path must not read as one of the broader causes below it.
  it.each([
    'Gateway inaccessible (incompatible_saved_state). this version of Hermes cannot use /home/x/timeout/state.db: state-35+4a762afe cannot read saved state in use: future_feature.',
    'Gateway inaccessible (profile_parked). session store unusable: incompatible_saved_state (saved_state): unverified: saved state could not be read: state_compat.writer.v1.'
  ])('classifies saved work this version cannot read, whichever gateway refused it', error => {
    expect(classifyLocalBootFailure(error)).toBe('savedState')
  })

  it.each([
    'Gateway inaccessible (storage_corrupt). the chat database is damaged: /home/x/timeout/state.db. To recover it, follow https://hermes-agent.nousresearch.com/docs/user-guide/session-storage-recovery#recovering-readable-rows-from-a-damaged-database.',
    'Gateway inaccessible (profile_parked). session store unusable: storage_corrupt (the chat database is damaged: /home/x/timeout/state.db. To recover it, follow https://hermes-agent.nousresearch.com/docs/user-guide/session-storage-recovery#recovering-readable-rows-from-a-damaged-database): database disk image is malformed.'
  ])('classifies a damaged chat database, whichever gateway refused it', error => {
    expect(classifyLocalBootFailure(error)).toBe('storageCorrupt')
  })

  it.each(['incompatible_saved_state', 'storage_corrupt'])('does not take a profile name for the reason (%s)', name => {
    const error = `Gateway inaccessible (unsafe_control_permissions). /home/x/.hermes/profiles/${name} has mode 0777, writable by another user.`

    expect(classifyLocalBootFailure(error)).toBeNull()
  })

  it('keeps the raw output out of the headline and behind details', () => {
    const raw =
      'Hermes backend exited before it became ready (1).\nRecent backend output:\nTraceback (most recent call last):'

    const copy = localBootFailureCopy(raw, CAUSES)

    expect(copy.headline).toBe(CAUSES.exitedEarly)
    expect(copy.headline).not.toMatch(/\(1\)|Traceback|ms\b/)
    expect(copy.rawDetail).toBe(raw)
  })

  it('falls back to the first raw line for an unknown failure, never a dump', () => {
    const copy = localBootFailureCopy('Something odd happened\nline 2\nline 3', CAUSES)

    expect(copy.headline).toBe('Something odd happened')
    expect(copy.rawDetail).toContain('line 3')
  })
})
