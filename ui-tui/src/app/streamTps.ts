/**
 * Live streaming throughput, measured in streamed deltas per second (`d/s`),
 * for the TUI status bar.
 *
 * The server-side `usage.avg_tps` is a rolling average over *completed* API
 * calls (see `tui_gateway/server.py`: sum(output tokens) / sum(latency) over
 * the last 10 calls, "CLI status-bar parity"), so it only moves when a call
 * finishes. The status bar reads better with a rate that moves while output is
 * still arriving, so this counter timestamps every streamed delta over a short
 * window instead.
 *
 * Provider streams reach the TUI as plain text deltas without a per-chunk
 * token count (usage arrives only at the end of the call), so this is a
 * delta-rate proxy, not a token rate. It is labelled `d/s` rather than `t/s`
 * and must not be presented as tokens.
 *
 * Mechanics, deliberately simple and mirroring the classic CLI bar's feel:
 *   - keep delta timestamps from the last {@link WINDOW_MS} (2 s);
 *   - divide by the real elapsed time since the first delta of the current
 *     burst while that 2 s window is not full, so an early burst is not
 *     understated; once it is full, the denominator is the window itself;
 *   - emit at most once per {@link THROTTLE_MS} (1 s) so the bar cannot flicker;
 *   - need at least {@link MIN_SAMPLES} deltas before a rate is meaningful;
 *     fewer than that is reported as `null` (clear the shown rate, even inside
 *     a throttle period) so a fast burst followed by a sparse stream does not
 *     leave the burst rate on screen;
 *   - rate = samples / elapsed seconds, rounded to one decimal.
 *
 * Pure and dependency-free: `accumulate(now)` takes the clock as an argument so
 * tests do not need fake timers.
 */

export const WINDOW_MS = 2000
const THROTTLE_MS = 1000
const MIN_SAMPLES = 3

export interface StreamTpsCounter {
  /**
   * Record a streamed delta at `now` (ms). Returns:
   *   - a number: fresh delta rate (d/s) to show;
   *   - `null`: the window holds fewer than MIN_SAMPLES deltas, so there is no
   *     valid estimate and the caller must clear the live rate (the bar falls
   *     back to the server average);
   *   - `undefined`: throttled, keep what is shown.
   */
  accumulate(now: number): number | null | undefined
  /** Drop all state; call on turn start and turn end. */
  reset(): void
}

export function createStreamTpsCounter(): StreamTpsCounter {
  let stamps: number[] = []
  let firstAt = 0
  let lastEmit = 0

  return {
    accumulate(now: number): number | null | undefined {
      while (stamps.length > 0 && stamps[0]! < now - WINDOW_MS) {
        stamps.shift()
      }

      // A delta after an empty window starts a fresh burst: its elapsed clock
      // starts here rather than at the previous burst's first delta, and so
      // does its throttle: the first rate waits a full THROTTLE_MS, so a few
      // deltas landing within milliseconds never read as a huge rate.
      if (stamps.length === 0) {
        firstAt = now
        lastEmit = now
      }

      stamps.push(now)

      const samples = stamps.length

      // Checked before the throttle: a stream that thinned out below
      // MIN_SAMPLES has no valid estimate, and staying silent here would leave
      // the last burst rate frozen on screen (the caller clears on `null`).
      if (samples < MIN_SAMPLES) {
        return null
      }

      if (now - lastEmit < THROTTLE_MS) {
        return undefined
      }

      lastEmit = now

      const elapsedMs = now - firstAt

      if (elapsedMs <= 0) {
        return undefined
      }

      const spanMs = Math.min(WINDOW_MS, elapsedMs)

      return Math.round((samples / (spanMs / 1000)) * 10) / 10
    },

    reset(): void {
      stamps = []
      firstAt = 0
      lastEmit = 0
    }
  }
}
