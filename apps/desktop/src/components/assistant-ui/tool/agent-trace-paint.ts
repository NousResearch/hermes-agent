import { type AgentTrace, lastPulseAt, LIVE_WINDOW_MS, stepHeight, type TraceClock } from './agent-trace-model'

export interface TraceLane {
  failed: boolean
  /** Centre line of the agent that started this one, when that row is listed. */
  parentY?: number
  trace: AgentTrace
  y: number
}

export interface TraceInk {
  line: string
  strong: string
  warm: string
}

/** Room right of "now" for the live dot and the curve back to the parent. */
const END_ROOM = 14
const DOT = 3
/** Farthest a branch runs from one line to the next with no text between them. */
const NEAR_PX = 48
/** A pulse's grain: a solid foot that breaks up towards the top. */
const COLUMNS = [
  [-DOT, 2],
  [0, 1],
  [DOT, 2]
] as const

const clamp = (value: number) => Math.min(1, Math.max(0, value))

/** How long a pulse or a live dot still changes shape after its call. */
export const PULSE_MS = 1_200

function paintPulse(ctx: CanvasRenderingContext2D, x: number, y: number, height: number) {
  const dots = Math.round(height)

  for (let dot = 0; dot < dots; dot += 1) {
    for (const [dx, every] of COLUMNS) {
      if (dot % every === 0 && (dot < dots * 0.6 || (dot + dx) % 2 === 0)) {
        ctx.fillRect(x + dx - 0.5, y - DOT - dot * 2, 1.5, 1.5)
      }
    }
  }
}

function paintLine(ctx: CanvasRenderingContext2D, lane: TraceLane, startX: number, endX: number) {
  const { failed, parentY, trace, y } = lane

  const alpha = ctx.globalAlpha

  ctx.beginPath()
  ctx.moveTo(Math.max(0, startX), y)
  ctx.lineTo(Math.max(0, endX), y)
  ctx.stroke()

  if (parentY === undefined) {
    return
  }

  // A branch that reaches past its neighbour crosses the text in between: keep it under the words.
  ctx.globalAlpha = y - parentY > NEAR_PX ? alpha * 0.4 : alpha
  ctx.beginPath()

  if (startX > END_ROOM) {
    ctx.moveTo(startX - END_ROOM, parentY)
    ctx.bezierCurveTo(startX - 2, parentY, startX - END_ROOM, y, startX, y)
  }

  if (trace.endedAt !== undefined && !failed && endX > 0) {
    ctx.moveTo(endX, y)
    ctx.bezierCurveTo(endX + 10, y, endX, parentY, endX + END_ROOM, parentY)
  }

  ctx.stroke()
  ctx.globalAlpha = alpha
}

function paintEnd(ctx: CanvasRenderingContext2D, lane: TraceLane, endX: number, now: number, ink: TraceInk, still: boolean) {
  if (lane.trace.endedAt === undefined) {
    const age = now - lastPulseAt(lane.trace)
    ctx.fillStyle = age < PULSE_MS ? ink.strong : ink.line
    ctx.beginPath()
    ctx.arc(endX, lane.y, 2.4 + (still ? 0 : 3 * Math.exp(-age / 330)), 0, Math.PI * 2)
    ctx.fill()
  } else if (lane.failed && endX > 0) {
    ctx.beginPath()
    ctx.moveTo(endX + 2, lane.y - 4)
    ctx.lineTo(endX + 10, lane.y + 4)
    ctx.moveTo(endX + 10, lane.y - 4)
    ctx.lineTo(endX + 2, lane.y + 4)
    ctx.stroke()
  }
}

/** Draw every agent's line. `still` keeps pulses at their resting height (reduced motion). */
export function paintTraces(
  ctx: CanvasRenderingContext2D,
  lanes: readonly TraceLane[],
  { clock, height, ink, still, width }: { clock: TraceClock; height: number; ink: TraceInk; still: boolean; width: number }
) {
  const right = width - END_ROOM
  const perMs = right / clock.windowMs
  const scrolls = clock.live && clock.windowMs === LIVE_WINDOW_MS
  // Once the line scrolls, pulses sit on a fixed grid in time so they don't shimmer; before that its scale still changes.
  const grid = !clock.live || scrolls ? DOT / perMs : 0
  const x = (at: number) => right - (clock.now - at) * perMs

  ctx.clearRect(0, 0, width, height)
  ctx.lineWidth = 1.25

  for (const lane of lanes) {
    const { failed, trace, y } = lane
    const endX = x(trace.endedAt ?? clock.now)

    ctx.strokeStyle = failed ? ink.warm : ink.line
    ctx.globalAlpha = 0.55
    paintLine(ctx, lane, x(trace.startedAt), endX)

    for (let index = trace.steps.length - 1; index >= 0; index -= 1) {
      const step = trace.steps[index]!
      const px = grid ? x(Math.round(step.at / grid) * grid) : Math.round(x(step.at))

      if (px < 0) {
        break
      }

      const age = clock.live ? clock.now - step.at : Infinity
      const pop = still || age > PULSE_MS ? 1 : Math.min(1, age / 200) * (1 + 0.8 * Math.exp(-age / 200))
      // Pulses fade only where they are about to leave.
      const edge = scrolls ? clamp(px / 40) : 1

      ctx.fillStyle = failed ? ink.warm : age < PULSE_MS ? ink.strong : ink.line
      ctx.globalAlpha = edge * (clock.live ? 0.75 + 0.25 * Math.exp(-age / 20_000) : 0.85)
      paintPulse(ctx, px, y, stepHeight(step.tool) * pop)
    }

    ctx.globalAlpha = 1
    paintEnd(ctx, lane, endX, clock.now, ink, still)
  }

  ctx.globalAlpha = 1
}
