/** Run an AppImage's own runtime (--appimage-mount, --appimage-extract) in the background, tied to this process. */
import { type ChildProcessByStdio, spawn } from 'node:child_process'
import type { Readable, Writable } from 'node:stream'

// Our end of stdin closes when we end it and also when this process is killed; either stops the runtime.
const TIED_SCRIPT = `exec 3<&0
"$0" "$@" & child=$!
(read -r _ <&3; kill "$child") & watch=$!
wait "$child"; status=$?
kill "$watch" 2>/dev/null
exit "$status"`

export function spawnTiedRuntime(
  appimage: string,
  args: string[],
  cwd?: string
): ChildProcessByStdio<Writable, Readable, Readable> {
  const child = spawn('nice', ['-n', '19', '/bin/sh', '-c', TIED_SCRIPT, appimage, ...args], {
    cwd,
    stdio: ['pipe', 'pipe', 'pipe']
  })

  // Ending the pipe of a runtime that is already gone must not surface as an uncaught error.
  child.stdin.on('error', () => undefined)

  return child
}
