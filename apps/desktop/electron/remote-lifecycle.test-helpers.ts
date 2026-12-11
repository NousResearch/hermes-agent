/**
 * A fake SshConnection for the remote-lifecycle suites: exec() is matched against an ordered list
 * of [regex|fn, response|fn] rules. First match wins; unmatched commands return ''.
 */
export function fakeSsh(rules: any[] = []) {
  const calls: string[] = []

  return {
    calls,
    async exec(cmd: string) {
      calls.push(cmd)

      // Existing lifecycle fixtures predate the install-wide relaunch gate.
      // Their default remote has no update marker; focused marker tests
      // use explicit SSH doubles to exercise live/uncertain transitions.
      const mutexWrapped = /setsid|nohup/.test(cmd) // spawn payloads run under the relaunch probe's marker gate

      if (cmd.includes('.hermes-update-in-progress') && !mutexWrapped) {
        return 'CLEAR'
      }

      const applicableRules = rules.filter(([matcher]) => {
        if (mutexWrapped && matcher instanceof RegExp && /kill -0/.test(matcher.source)) {
          return false
        }

        return !(mutexWrapped && matcher instanceof RegExp && /python3 -c/.test(matcher.source))
      })

      if (
        (cmd.includes('os.kill(pid') && !cmd.includes('pidfd_open') && !mutexWrapped) ||
        cmd.includes('printf TERMINATED')
      ) {
        return 'TERMINATED'
      }

      for (const [matcher, resp] of applicableRules) {
        const hit = typeof matcher === 'function' ? matcher(cmd) : matcher.test(cmd)

        if (hit) {
          const out = typeof resp === 'function' ? resp(cmd) : resp

          if (out instanceof Error) {
            throw out
          }

          return out
        }
      }

      return ''
    }
  }
}
