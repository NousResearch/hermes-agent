import {
  atom,
  Button,
  CHAT_OVERLAY_AREA,
  icons,
  Tip,
  ToggleRow,
  useChatOverlay,
  usePluginI18n,
  useTheme,
  useValue
} from '@hermes/plugin-sdk'
import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'

const ID = 'winter-mode'
const COLUMNS = 120
const FRAME_MS = 32
const FILL_SECONDS = 600 // bare to full
const BRUSH = 52 // px around the pointer
const BANK = 1.1 // how far above full a plowed bank may rise
const PILE = 1.25 // the same for a burst snowball
const ROLL_START = 50 // px pushed one way before the snow balls up
const GATHER = 0.2 // share of the lifted snow that sticks to the ball
const GRAVITY = 1100 // px/s², like the speeds below in px/s
const BRUSH_SPEED = 140 // the most a passing pointer gives the ball
const BREAK_SPEED = 750 // an impact that shatters it
const REPOSE = 1.1 // the steepest slope loose snow holds
const LIVE_DRIFT = 26
const FLAKE_AREA = 5300 // one flake per this many square pixels
// The host reports the composer's top edge but not its height.
const COMPOSER_CLEARANCE = 190

/** 1 December to 6 January, whatever the year. */
export const inSeason = date => date.getMonth() === 11 || (date.getMonth() === 0 && date.getDate() <= 6)

const clamp = (value, low, high) => Math.min(high, Math.max(low, value))
const bump = (u, at, width) => Math.exp(-(((u - at) / width) ** 2))

/** Drift height at u (0..1 across the composer), as a share of its peak. */
export function driftShape(u) {
  const edge = clamp(Math.min(u, 1 - u) / 0.1, 0, 1)
  const shoulder = Math.sqrt(1 - (1 - edge) ** 2)
  return shoulder * (0.64 + 0.1 * bump(u, 0.42, 0.14) + 0.32 * bump(u, 0.76, 0.11) + 0.03 * Math.sin(u * 21))
}

/** Hill height at u (0..1 across the pane): a slope in each corner, a valley between. */
export function hillShape(u) {
  const left = 0.86 * bump(u, 0.02, 0.15) + 0.3 * bump(u, 0.23, 0.06)
  const right = 0.98 * bump(u, 0.99, 0.12) + 0.72 * bump(u, 0.79, 0.11) + 0.12 * bump(u, 0.58, 0.08)
  return Math.max(0, left + right - 0.03)
}

/** `fill` is each column's share of its full height, so a pane that resizes keeps its snow.
 *  `dug` is where a stroke wants that share to end up: the snow gives way over a few frames. */
export function createField(shape, fill = 0) {
  return {
    full: Float32Array.from({ length: COLUMNS }, (_, i) => shape(i / (COLUMNS - 1))),
    fill: new Float32Array(COLUMNS).fill(fill),
    dug: new Float32Array(COLUMNS).fill(Infinity),
    ball: null,
    pushed: 0
  }
}

export const columnHeight = (field, peak, i) => peak * field.full[i] * field.fill[i]

/** Snow falls evenly, and neighbours even out, so a wiped edge slumps. */
export function growField({ fill, dug }, seconds) {
  const slump = Math.min(0.4, seconds * 0.4)
  let previous = fill[0]
  for (let i = 0; i < COLUMNS; i++) {
    const own = fill[i]
    if (dug[i] < own) {
      const left = own + (dug[i] - own) * Math.min(1, seconds * 11)
      fill[i] = left
      if (left - dug[i] < 0.01) {
        dug[i] = Infinity
      }
    } else {
      dug[i] = Infinity
      const settled = own + ((previous + fill[Math.min(COLUMNS - 1, i + 1)]) / 2 - own) * slump
      fill[i] = settled > 1 ? settled + (1 - settled) * Math.min(1, seconds * 0.02) : Math.min(1, settled + seconds / FILL_SECONDS)
    }
    previous = own
  }
}

/** Snow steeper than it can hold slides down, except where the full drift is that steep itself. */
export function slideField(field, { width, peak }, seconds) {
  const { fill, full } = field
  if (width <= 0 || peak <= 0) {
    return
  }
  const hold = (width / (COLUMNS - 1)) * REPOSE
  const share = Math.min(1, seconds * 12) / 2
  for (let pass = 0; pass < 4; pass++) {
    for (let i = 0; i < COLUMNS - 1; i++) {
      const drop = columnHeight(field, peak, i) - columnHeight(field, peak, i + 1)
      const over = Math.abs(drop) - Math.max(hold, Math.abs(full[i] - full[i + 1]) * peak * BANK)
      if (over > 0 && Math.min(full[i], full[i + 1]) > 0.05) {
        const moved = (Math.sign(drop) * over * share) / peak
        fill[i] -= moved / full[i]
        fill[i + 1] += moved / full[i + 1]
      }
    }
  }
}

/** Press a soft hollow under the pointer and bank part of the snow ahead of the stroke.
 *  Returns how many pixels of snow gave way at the deepest column. */
export function wipeField(field, { left, width, base, peak }, x, y, direction = 0) {
  if (width <= 0 || peak <= 0 || y > base + 10) {
    return 0
  }
  const { dug, fill, full } = field
  const step = width / (COLUMNS - 1)
  const at = Math.round((x - left) / step)
  // Only when the pointer is in the snow, not hovering above it.
  if (at < 0 || at >= COLUMNS || y < base - columnHeight(field, peak, at) - 10) {
    return 0
  }
  const reach = Math.ceil(BRUSH / step)
  const floor = base - y - 12
  let deepest = 0
  let moved = 0
  for (let i = Math.max(0, at - reach); i <= Math.min(COLUMNS - 1, at + reach); i++) {
    const near = clamp(1 - Math.abs(left + i * step - x) / BRUSH, 0, 1)
    const press = near * near * (3 - 2 * near)
    const height = columnHeight(field, peak, i)
    // A fixed bowl: going over it again does not carve its rim into a cliff.
    const drop = height - Math.max(0, floor + (1 - press) * peak)
    if (drop > 0.05) {
      const before = Math.min(dug[i], fill[i])
      dug[i] = Math.min(before, (height - drop) / (peak * full[i]))
      moved += before - dug[i]
      deepest = Math.max(deepest, drop)
    }
  }
  for (let i = 1; direction && i <= reach; i++) {
    const bank = at + Math.sign(direction) * (reach + i)
    if (bank >= 0 && bank < COLUMNS && fill[bank] < BANK) {
      fill[bank] = Math.min(BANK, fill[bank] + (moved / reach) * 0.35 * Math.sin((i / reach) * Math.PI))
    }
  }
  return deepest
}

/** One step of a pointer stroke: nudge the ball if it is in the way, else wipe.
 *  A steady push along the snow balls it up. Returns the depth wiped, like wipeField. */
export function strokeField(field, box, x, y, dx, dy, speed) {
  const { ball } = field
  if (ball) {
    const centre = ballCentre(ball, box)
    if (Math.hypot(x - centre.x, y - centre.y) < ball.r + 8) {
      const given = clamp(speed * 0.6, -BRUSH_SPEED, BRUSH_SPEED)
      // Only from behind, and the heavier the ball the longer it takes to get going.
      if ((centre.x - x) * dx > 0 && (given - ball.vx) * given > 0) {
        ball.vx += (given - ball.vx) * (1 - Math.exp((-14 * Math.abs(dx)) / ball.r ** 2))
      }
      return 0
    }
  }
  const depth = wipeField(field, box, x, y, dx)
  if (field.pushed * dx < 0 || (Math.abs(dy) > 3 && Math.abs(dy) > Math.abs(dx))) {
    field.pushed = 0
  }
  field.pushed += depth > 0 ? dx : 0
  if (!ball && Math.abs(field.pushed) > ROLL_START) {
    const at = (x + Math.sign(dx) * 5 - box.left) / box.width
    field.ball = { at, lift: heightAt(field, box, x), vx: clamp(speed * 0.6, -90, 90), vy: 0, r: 5, turn: 0, spin: 0, held: null }
    field.pushed = 0
  }
  return depth
}

/** `lift` is the ball's underside above the composer; it sinks into the snow a little. */
export function ballCentre({ at, lift, r }, box) {
  const x = box.left + at * box.width
  return { x, y: box.base + cornerDrop(box, x) - lift - r * 0.92 }
}

/** Take a round-bottomed strip off the snow at x, `way` px of it. Returns the area lifted.
 *  The strip is as wide as the ball: column by column it would leave teeth. */
function carve(field, { left, width, peak }, x, r, way) {
  const { fill, full } = field
  const step = width / (COLUMNS - 1)
  const at = (x - left) / step
  const reach = Math.max(r / step, 1.5)
  let lifted = 0
  for (let i = Math.max(0, Math.ceil(at - reach)); i <= Math.min(COLUMNS - 1, at + reach); i++) {
    const height = columnHeight(field, peak, i)
    const share = Math.min(1, (way * 0.75 * (1 - ((i - at) / reach) ** 2)) / (reach * step))
    const taken = clamp(height - 1, 0, Math.max(5, r * 0.7)) * share
    if (taken > 0) {
      fill[i] = (height - taken) / (peak * full[i])
      lifted += taken * step
    }
  }
  return lifted
}

/** Move the ball under its own weight, or towards `held`, the point a pointer pulls it to.
 *  Rolling, it lifts the snow it crosses and grows by it. Too big or hit too hard, it falls
 *  into a pile; past the composer's edge it drops to the floor. Returns where it broke, or null.
 *  shortcut: it always bursts down there, give the hills a ball of their own to let it roll on. */
export function moveBall(field, box, seconds) {
  const { ball } = field
  if (!ball || seconds <= 0 || box.width <= 0 || box.peak <= 0) {
    return null
  }
  const steps = Math.ceil(seconds * 120)
  const dt = seconds / steps
  for (let step = 0; step < steps; step++) {
    const x = box.left + ball.at * box.width
    const side = ball.r * 0.6
    const behind = heightAt(field, box, x - side)
    const ahead = heightAt(field, box, x + side)
    const beside = ball.at < 0 || ball.at > 1
    const ground = beside ? -Infinity : Math.min(behind, heightAt(field, box, x), ahead)
    const grounded = ball.lift <= ground + 0.5 && ball.vy <= 0

    ball.vy -= GRAVITY * dt
    if (ball.held) {
      // A spring, so a big ball trails the pointer and swings when it stops.
      const centre = ballCentre(ball, box)
      const grip = clamp(14 / ball.r, 0.5, 1)
      ball.vx += ((ball.held.x - centre.x) * 260 - ball.vx * 28) * grip * dt
      ball.vy += ((centre.y - ball.held.y) * 260 - ball.vy * 28) * grip * dt
    } else if (grounded) {
      const slope = clamp((ahead - behind) / (side * 2), -0.6, 0.6)
      ball.vx = (ball.vx - slope * 260 * dt) * Math.exp(-dt * (1.4 + Math.min(ground, 20) * 0.07))
      if (Math.abs(ball.vx) < 3 && Math.abs(slope) < 0.3) {
        ball.vx = 0
      }
    }

    const from = ball.at
    const to = from + (ball.vx * dt) / box.width
    ball.at = clamp(to, (ball.r - box.left) / box.width, (box.room - ball.r - box.left) / box.width)
    if (beside && ball.lift < -ball.r && ball.at >= 0 && ball.at <= 1) {
      ball.at = from // against the composer's side
    }
    if (ball.at !== to) {
      ball.vx *= -0.35
    }
    ball.lift += ball.vy * dt
    if (grounded) {
      ball.spin = ((ball.at - from) * box.width) / ball.r / dt
    }
    ball.turn += ball.spin * dt

    let broken = false
    if (ball.lift < ground) {
      const impact = -ball.vy
      broken = impact > BREAK_SPEED
      if (impact > 120) {
        carve(field, box, x, ball.r * 1.3, (ball.r * impact) / 500)
        ball.thud = impact
      }
      ball.vy = impact > 120 ? impact * 0.22 : Math.max(0, ball.vy)
      ball.lift += (ground - ball.lift) * Math.min(1, dt * 30)
    }

    // Some slack: the ground gives way under the ball, and it must not skip a stretch for that.
    const way = Math.abs(ball.at - from) * box.width
    const lifted = way && ball.lift <= ground + 2 ? carve(field, box, x, ball.r, way) : 0
    ball.r = Math.sqrt(ball.r ** 2 + (lifted * GATHER) / Math.PI)
    // Only while it grows: a big ball survives the switch to a chat with less room.
    if (broken || (lifted > 0 && ball.r >= Math.min(box.width * 0.048, box.peak * 0.7))) {
      heapSnow(field, box, x, ball.r)
      field.ball = null
      return { ...ballCentre(ball, box), r: ball.r }
    }
    const { y } = ballCentre(ball, box)
    if (beside && !ball.held && y + ball.r > box.floor(x)) {
      field.ball = null
      return { x, y, r: ball.r, fell: true }
    }
  }
  return null
}

/** What is left of a ball of radius r that broke at x. */
export function heapSnow({ fill, full }, box, x, r) {
  for (let i = 0; i < COLUMNS; i++) {
    const pile = r * bump(box.left + (i / (COLUMNS - 1)) * box.width, x, r * 1.8)
    if (full[i] > 0.05) {
      fill[i] = Math.max(fill[i], Math.min(PILE, fill[i] + pile / (box.peak * full[i])))
    }
  }
}

function heightAt(field, { left, width, peak }, x) {
  const at = ((x - left) / width) * (COLUMNS - 1)
  if (!(at >= 0 && at <= COLUMNS - 1)) {
    return 0
  }
  // Between the columns, not the nearest one: on steps a ball never comes to rest.
  const i = Math.min(COLUMNS - 2, Math.floor(at))
  const low = columnHeight(field, peak, i)
  return low + (columnHeight(field, peak, i + 1) - low) * (at - i)
}

/** How far the composer's rounded corner drops below its top edge at x. */
export function cornerDrop({ left, width, corner = 0 }, x) {
  const inside = clamp(Math.min(x - left, left + width - x), 0, corner)
  return corner - Math.sqrt(corner ** 2 - (corner - inside) ** 2)
}

/** Snow is the lighter end of the theme, its shade a step towards the darker one. */
function themeSnow(canvas) {
  const probe = document.createElement('canvas').getContext('2d', { willReadFrequently: true })
  const read = value => {
    canvas.style.color = value
    probe.clearRect(0, 0, 1, 1)
    probe.fillStyle = getComputedStyle(canvas).color
    probe.fillRect(0, 0, 1, 1)
    return [...probe.getImageData(0, 0, 1, 1).data].slice(0, 3)
  }
  const ink = read('var(--ui-base)')
  const ground = read('var(--ui-bg-chrome)')
  canvas.style.color = ''
  const sum = color => color[0] + color[1] + color[2]
  const onLight = sum(ground) > sum(ink)
  const [dark, light] = onLight ? [ink, ground] : [ground, ink]
  const mix = share => `rgb(${light.map((c, i) => Math.round(c + (dark[i] - c) * share)).join(' ')})`
  return onLight
    ? { snow: mix(0.07), shade: mix(0.11), speck: mix(0.24), flake: mix(0.4) }
    : { snow: mix(0.03), shade: mix(0.06), speck: mix(0.22), flake: mix(0.08) }
}

function grain(ctx, color) {
  const tile = document.createElement('canvas')
  tile.width = tile.height = 160
  const paint = tile.getContext('2d')
  paint.fillStyle = color
  for (let i = 0; i < 5200; i++) {
    paint.globalAlpha = Math.random() * 0.55
    paint.fillRect(Math.random() * 160, Math.random() * 160, 1, 1)
  }
  return ctx.createPattern(tile, 'repeat')
}

function newFlake(width, height, anywhere) {
  return {
    x: Math.random() * width,
    y: anywhere ? Math.random() * height : -5,
    size: 0.75 + Math.random() * 0.95,
    speed: 16 + Math.random() * 26,
    sway: Math.random() * Math.PI * 2,
    tilt: Math.random() * Math.PI,
    alpha: 0.45 + Math.random() * 0.5,
    // Some pass behind the composer instead of settling on it.
    behind: Math.random() < 0.4
  }
}

function drawField(ctx, field, box, colors, lip) {
  if (box.width <= 0 || box.peak <= 0) {
    return
  }
  const h = field.fill.map((_, i) => columnHeight(field, box.peak, i))
  // A quadratic spline through the columns, fine enough to follow the corner.
  const height = x => {
    const u = ((x - box.left) / box.width) * (COLUMNS - 1)
    const i = clamp(Math.round(u), 0, COLUMNS - 1)
    const t = u - i
    return 0.5 * (0.5 - t) ** 2 * h[Math.max(0, i - 1)] + (0.75 - t * t) * h[i] + 0.5 * (0.5 + t) ** 2 * h[Math.min(COLUMNS - 1, i + 1)]
  }
  const points = Math.ceil(box.width / 2)
  const path = new Path2D()
  for (let i = 0; i <= points; i++) {
    const x = box.left + (i / points) * box.width
    path.lineTo(x, box.base + cornerDrop(box, x) - height(x))
  }
  for (let i = points; i >= 0; i--) {
    // The lower edge laps over the composer, and thins out where the snow is gone.
    const x = box.left + (i / points) * box.width
    const lap = Math.min(1, height(x) / 8) * lip * (0.7 + 0.3 * Math.sin(x * 0.06))
    path.lineTo(x, box.base + cornerDrop(box, x) + lap)
  }
  path.closePath()

  ctx.save()
  ctx.fillStyle = colors.snow
  ctx.fill(path)
  ctx.clip(path)
  ctx.fillStyle = colors.shade
  const peak = Math.max(...h)
  for (const [from, to] of [
    [0.14, 0.27],
    [0.44, 0.68],
    [0.77, 1.1]
  ]) {
    const a = box.left + from * box.width
    const b = box.left + to * box.width
    const lean = Math.min(peak, box.width * 0.12)
    ctx.beginPath()
    ctx.moveTo(a + lean, box.base - peak)
    ctx.bezierCurveTo(a + lean, box.base - peak * 0.45, a - lean * 0.6, box.base - peak * 0.5, a - lean, box.base + lip)
    ctx.lineTo(b - lean, box.base + lip)
    ctx.bezierCurveTo(b - lean * 0.4, box.base - peak * 0.4, b + lean * 0.4, box.base - peak * 0.5, b, box.base - peak)
    ctx.fill()
  }
  ctx.fillStyle = colors.grain
  ctx.fillRect(box.left, box.base - peak - 2, box.width, peak + lip + (box.corner ?? 0) + 4)
  ctx.restore()
}

function drawBall(ctx, ball, box, colors) {
  const { r, turn } = ball
  const { x, y } = ballCentre(ball, box)
  ctx.save()
  ctx.translate(x, y)
  ctx.rotate(turn)
  const path = new Path2D()
  for (let a = 0; a < Math.PI * 2; a += 0.2) {
    const lump = r * (1 + 0.025 * Math.sin(a * 3) + 0.02 * Math.sin(a * 5 + 1))
    path.lineTo(Math.cos(a) * lump, Math.sin(a) * lump)
  }
  path.closePath()
  ctx.fillStyle = colors.snow
  ctx.fill(path)
  ctx.lineWidth = 1
  ctx.strokeStyle = colors.speck
  ctx.globalAlpha *= 0.5
  ctx.stroke(path)
  ctx.globalAlpha *= 2
  ctx.clip(path)
  // Off centre, so the turning shows.
  ctx.fillStyle = colors.shade
  ctx.beginPath()
  ctx.ellipse(r * 0.5, r * 0.3, r * 0.75, r * 0.5, 0.9, 0, Math.PI * 2)
  ctx.fill()
  ctx.fillStyle = colors.grain
  ctx.fillRect(-r * 1.1, -r * 1.1, r * 2.2, r * 2.2)
  ctx.restore()
}

/** Everything the painter needs from the pane, in its local CSS pixels. */
export function sceneBoxes({ width, height, composer, landing }, corner = 0) {
  const room = Math.min(height * 0.25, height - composer.top - COMPOSER_CLEARANCE)
  const peak = landing ? clamp(composer.width * 0.14, 30, 90) : LIVE_DRIFT
  return {
    drift: {
      left: composer.left,
      width: composer.width,
      base: composer.top,
      peak: Math.min(peak, composer.top),
      corner,
      // What a ball beside the composer has around it: the pane's width and the floor below.
      room: width,
      floor: () => height
    },
    hills: { left: 0, width, base: height, peak: landing && room > 30 ? room : 0 }
  }
}

/** The host counts the notices floating above the composer (a lost connection, a send target) as its
*  top edge, and this layer lies over them. Returns the composer without them, and a clip that cuts
*  them out of the layer, for the eye and the pointer alike. Null when there are none. */
export function noticesIn(dock, layer, chat) {
  const pane = layer.getBoundingClientRect()
  const scale = pane.width / chat.width
  const local = element => {
    const { left, top, width, height } = element.getBoundingClientRect()
    return { left: (left - pane.left) / scale, top: (top - pane.top) / scale, width: width / scale, height: height / scale }
  }
  let holes = ''
  for (const notice of dock.querySelectorAll('[data-slot="composer-above"] > *, [data-slot="composer-reply-bar"]')) {
    const { left, top, width, height } = local(notice)
    if (width > 0 && height > 0) {
      const r = Math.min(parseFloat(getComputedStyle(notice).borderTopLeftRadius) || 0, width / 2, height / 2)
      const arc = (x, y) => `a${r} ${r} 0 0 1 ${x} ${y}`
      holes += `M${left + r} ${top}h${width - 2 * r}${arc(r, r)}v${height - 2 * r}${arc(-r, r)}h${2 * r - width}${arc(-r, -r)}v${2 * r - height}${arc(r, -r)}Z`
    }
  }
  if (!holes) {
    return null
  }
  const clipPath = `path(evenodd, "M0 0H${chat.width}V${pane.height / scale}H0Z${holes}")`
  const strip = dock.querySelector('[data-slot="composer-above"]')
  const input = dock.querySelector('[data-slot="composer-surface"]')
  if (!strip || !input || local(strip).height <= 0) {
    return { clipPath, composer: chat.composer }
  }
  const { left, top, width } = local(input)
  const cards = [...dock.querySelectorAll('.status-drawer, .free-plan-limit-strip')].map(local).filter(card => card.height > 0)
  return { clipPath, composer: { left, top: Math.min(top, ...cards.map(card => card.top)), width } }
}

function useNotices(layerRef, chat) {
  const [notices, setNotices] = useState(null)
  useLayoutEffect(() => {
    const dock = layerRef.current.closest('[data-chat-surface]')?.querySelector('[data-slot="composer-dock"]')
    const measure = () => setNotices(dock ? noticesIn(dock, layerRef.current, chat) : null)
    measure()
    // The host only reports a new height; a notice can also change its text and with it its width.
    const strip = dock?.querySelector('[data-slot="composer-above"]')
    const observer = new MutationObserver(measure)
    if (strip) {
      observer.observe(strip, { characterData: true, childList: true, subtree: true })
    }
    return () => observer.disconnect()
  }, [chat, layerRef])
  return notices
}

export const createSnowfall = (fill = 0) => ({
  drift: createField(driftShape, fill),
  hills: createField(hillShape, fill),
  at: null
})

/** Every chat has its own snow, bare when first shown. Drafts have no id and share theirs. A chat
 *  not opened for the last 30 others starts bare again.
 *  shortcut: lost with the runtime id (app or gateway restart), store it if that bothers. */
const snowfalls = new Map()
const KEPT_SNOWFALLS = 30
export function snowfallOf(sessionId) {
  const snow = snowfalls.get(sessionId) ?? createSnowfall()
  // Back in as the newest: the first key is always the chat not opened for longest.
  snowfalls.delete(sessionId)
  snowfalls.set(sessionId, snow)
  if (snowfalls.size > KEPT_SNOWFALLS) {
    snowfalls.delete(snowfalls.keys().next().value)
  }
  return snow
}

/** Seconds since this snow last moved. Two views of one chat do not grow it twice, and what
 *  fell while the chat was hidden is caught up at once. */
export function claimTime(snow, now) {
  const elapsed = Math.max(0, (now - (snow.at ?? now)) / 1000)
  snow.at = now
  return elapsed
}

function startSnow(canvas, handle, chatRef, still) {
  const ctx = canvas.getContext('2d')
  const colors = themeSnow(canvas)
  colors.grain = grain(ctx, colors.speck)
  // The host reports no radius: let the browser resolve the theme's own.
  canvas.style.borderRadius = 'var(--portal-radius-composer, 12px)'
  const corner = parseFloat(getComputedStyle(canvas).borderTopLeftRadius) || 0
  canvas.style.borderRadius = ''
  const snow = still ? createSnowfall(1) : snowfallOf(chatRef.current.sessionId)
  const { drift, hills } = snow
  const powder = []
  const flakes = []
  let pointer = null
  let frame = 0
  let last = 0
  let sized = ''
  let pane = null

  function resize({ width, height, landing }) {
    const ratio = Math.min(2, window.devicePixelRatio || 1)
    const key = `${width}|${height}|${ratio}`
    if (key === sized) {
      return
    }
    sized = key
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(height * ratio)
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    for (const flake of flakes) {
      flake.x *= width / pane.width
      flake.y *= height / pane.height
    }
    pane = { width, height }
    const count = Math.round(clamp((width * height) / FLAKE_AREA, 20, 260) * (landing ? 1 : 0.5))
    flakes.length = Math.min(flakes.length, count)
    while (flakes.length < count) {
      flakes.push(newFlake(width, height, true))
    }
  }

  function puff(x, y, vx, scale = 1, weight = 90) {
    powder.push({
      x,
      y,
      vx,
      weight,
      vy: -14 - Math.random() * 34 * scale,
      size: (0.6 + Math.random() * 0.9) * scale,
      tilt: Math.random() * Math.PI,
      life: 0.6 + Math.random() * 0.4
    })
  }

  function paint(seconds) {
    const chat = chatRef.current
    const { width, height, composer } = chat
    resize(chat)
    const boxes = sceneBoxes(chat, corner)
    const grown = claimTime(snow, performance.now())
    growField(drift, grown)
    growField(hills, grown)
    slideField(drift, boxes.drift, Math.min(0.1, grown))
    slideField(hills, boxes.hills, Math.min(0.1, grown))
    boxes.drift.floor = x => height - heightAt(hills, boxes.hills, x)
    const burst = moveBall(drift, boxes.drift, Math.min(0.1, grown))
    if (burst?.fell && boxes.hills.peak > 0) {
      heapSnow(hills, boxes.hills, burst.x, burst.r)
    }
    for (let i = 0; burst && i < 34; i++) {
      const side = i % 2 ? 1 : -1
      // Every third piece is a lump that drops, the rest is powder that hangs.
      const lump = i % 3 === 0
      puff(
        burst.x + side * burst.r * Math.random(),
        burst.y + (Math.random() - 0.5) * burst.r,
        side * (30 + Math.random() * 90),
        lump ? 2 + burst.r * 0.08 : 2,
        lump ? 620 : 90
      )
    }
    const { ball } = drift
    if (ball) {
      const { x, y } = ballCentre(ball, boxes.drift)
      const depth = heightAt(drift, boxes.drift, x)
      for (let i = 0; i < (ball.thud ?? 0) / 60 && depth > 2; i++) {
        const side = i % 2 ? 1 : -1
        puff(x + side * ball.r, y + ball.r * 0.8, side * (20 + Math.random() * ball.thud * 0.2), 1.4)
      }
      ball.thud = 0
      if (Math.abs(ball.vx) > 90 && depth > 3 && ball.lift < depth + 2 && Math.random() < seconds * 25) {
        puff(x - Math.sign(ball.vx) * ball.r * 0.7, y + ball.r * 0.7, -ball.vx * 0.15)
      }
    }
    ctx.clearRect(0, 0, width, height)

    ctx.fillStyle = colors.flake
    for (const flake of flakes) {
      flake.y += flake.speed * seconds
      flake.sway += seconds * 0.8
      flake.x += Math.sin(flake.sway) * 9 * seconds
      const over = flake.x > composer.left && flake.x < composer.left + composer.width
      const landed = over && !flake.behind && flake.y > composer.top - heightAt(drift, boxes.drift, flake.x)
      if (flake.y > height || (landed && !still)) {
        Object.assign(flake, newFlake(width, height, false))
      }
      if (over && flake.y > composer.top - 2 && flake.y < composer.top + COMPOSER_CLEARANCE - 30) {
        continue
      }
      ctx.globalAlpha = flake.alpha * clamp((flake.y - 20) / 110, 0, 1)
      ctx.beginPath()
      ctx.ellipse(flake.x, flake.y, flake.size * 1.35, flake.size * 0.8, flake.tilt, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.globalAlpha = 1

    drawField(ctx, hills, boxes.hills, colors, 0)
    drawField(ctx, drift, boxes.drift, colors, 5)
    handle.style.display = drift.ball ? 'block' : 'none'
    if (drift.ball) {
      drawBall(ctx, drift.ball, boxes.drift, colors)
      const { x, y } = ballCentre(drift.ball, boxes.drift)
      const reach = Math.max(12, drift.ball.r + 3)
      handle.style.width = handle.style.height = `${reach * 2}px`
      handle.style.transform = `translate(${x - reach}px, ${y - reach}px)`
    }

    ctx.fillStyle = colors.flake
    for (let i = powder.length - 1; i >= 0; i--) {
      const p = powder[i]
      p.life -= seconds * 1.3
      if (p.life <= 0) {
        powder.splice(i, 1)
        continue
      }
      p.vy += p.weight * seconds
      p.x += p.vx * seconds
      p.y += p.vy * seconds
      ctx.globalAlpha = p.life * 0.8
      ctx.beginPath()
      ctx.ellipse(p.x, p.y, p.size * 1.35, p.size * 0.8, p.tilt, 0, Math.PI * 2)
      ctx.fill()
    }
    ctx.globalAlpha = 1
  }

  function wipe({ x, y }) {
    const boxes = sceneBoxes(chatRef.current, corner)
    const now = performance.now()
    const from = pointer ?? { x, y, now }
    pointer = { x, y, now }
    if (drift.ball?.held) {
      return
    }
    const speed = ((x - from.x) / Math.max(8, now - from.now)) * 1000
    // A fast stroke arrives as a few distant points: dig along the line between them.
    const steps = clamp(Math.ceil(Math.hypot(x - from.x, y - from.y) / 12), 1, 80)
    let depth = 0
    for (let i = 1; i <= steps; i++) {
      const px = from.x + ((x - from.x) * i) / steps
      const py = from.y + ((y - from.y) * i) / steps
      depth = Math.max(depth, strokeField(drift, boxes.drift, px, py, (x - from.x) / steps, (y - from.y) / steps, speed))
      depth = Math.max(depth, wipeField(hills, boxes.hills, px, py, x - from.x))
    }
    for (let i = 0; depth > 2 && i < 3 && powder.length < 60; i++) {
      puff(
        x + (Math.random() - 0.5) * BRUSH,
        y - Math.random() * 6,
        (Math.random() - 0.5) * 40 + clamp((x - from.x) * 1.5, -50, 50)
      )
    }
  }

  if (still) {
    paint(0)
    return { drag() {}, grab() {}, onActivity() {}, release() {}, repaint: () => paint(0), stop() {} }
  }

  function onActivity(activity) {
    if (activity.type === 'pointer') {
      wipe(activity)
    } else if (activity.type === 'leave') {
      pointer = null
      drift.pushed = 0
    }
  }

  let grip = null
  function local({ clientX, clientY }) {
    const rect = canvas.getBoundingClientRect()
    const scale = pane.width / rect.width
    return { x: (clientX - rect.left) * scale, y: (clientY - rect.top) * scale }
  }
  function grab(event) {
    if (drift.ball) {
      const at = local(event)
      const centre = ballCentre(drift.ball, sceneBoxes(chatRef.current, corner).drift)
      grip = { x: centre.x - at.x, y: centre.y - at.y }
      drift.ball.held = centre
    }
  }
  function drag(event) {
    if (drift.ball?.held) {
      const at = local(event)
      drift.ball.held = { x: at.x + grip.x, y: at.y + grip.y }
    }
  }
  function release() {
    if (drift.ball) {
      drift.ball.held = null
    }
  }

  function tick(now) {
    frame = requestAnimationFrame(tick)
    const { ball } = drift
    // Snow is slow, a ball in motion is not.
    if (!(ball && (ball.held || ball.vx || ball.vy)) && now - last < FRAME_MS) {
      return
    }
    // A hidden window stops the frames: flakes and powder do not replay the gap.
    const seconds = Math.min(0.1, (now - last) / 1000)
    last = now
    paint(seconds)
  }
  frame = requestAnimationFrame(tick)
  return {
    drag,
    grab,
    onActivity,
    release,
    repaint() {},
    stop() {
      cancelAnimationFrame(frame)
      release()
    }
  }
}

const HANDLE_STYLE = {
  position: 'absolute',
  top: 0,
  left: 0,
  display: 'none',
  borderRadius: '50%',
  cursor: 'grab',
  pointerEvents: 'auto',
  touchAction: 'none'
}

function Snow({ chat: reported }) {
  const layerRef = useRef(null)
  const notices = useNotices(layerRef, reported)
  const chat = useMemo(() => (notices ? { ...reported, composer: notices.composer } : reported), [notices, reported])
  const canvasRef = useRef(null)
  const handleRef = useRef(null)
  const chatRef = useRef(chat)
  const sceneRef = useRef(null)
  const { theme, renderedMode } = useTheme()

  useEffect(() => {
    chatRef.current = chat
    sceneRef.current?.repaint()
  }, [chat])

  useEffect(() => {
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)')
    const start = () => {
      sceneRef.current?.stop()
      sceneRef.current = startSnow(canvasRef.current, handleRef.current, chatRef, motion.matches)
    }
    start()
    motion.addEventListener('change', start)
    return () => {
      motion.removeEventListener('change', start)
      sceneRef.current?.stop()
      sceneRef.current = null
    }
  }, [theme, renderedMode])

  // The host drops every listener when it rebuilds the composer, and hands over a new onActivity.
  const { onActivity } = chat
  useEffect(() => onActivity(activity => sceneRef.current?.onActivity(activity)), [onActivity])

  const { drift } = sceneBoxes(chat, 0)
  return jsxs('div', {
    ref: layerRef,
    style: { position: 'absolute', inset: 0, clipPath: notices?.clipPath },
    children: [
      jsx('canvas', {
        'aria-hidden': true,
        ref: canvasRef,
        style: { position: 'absolute', inset: 0, width: '100%', height: '100%' }
      }),
      // A finger on the snow would scroll, and the browser then stops reporting it. A new chat has
      // nothing to scroll; in a running one the messages come first, there only the ball is held.
      chat.landing &&
        window.matchMedia('(pointer: coarse)').matches &&
        jsx('div', {
          'aria-hidden': true,
          onMouseDown: event => event.preventDefault(),
          style: {
            position: 'absolute',
            left: drift.left,
            top: drift.base - drift.peak,
            width: drift.width,
            height: drift.peak,
            pointerEvents: 'auto',
            touchAction: 'none'
          }
        }),
      // Besides that, the only part of the scene that takes the pointer: it lies on the ball.
      jsx('div', {
        'aria-hidden': true,
        onLostPointerCapture: () => sceneRef.current?.release(),
        // Keeps the caret in the composer.
        onMouseDown: event => event.preventDefault(),
        onPointerDown: event => {
          if (event.button === 0) {
            event.currentTarget.setPointerCapture(event.pointerId)
            sceneRef.current?.grab(event)
          }
        },
        onPointerMove: event => sceneRef.current?.drag(event),
        ref: handleRef,
        style: HANDLE_STYLE
      })
    ]
  })
}

function Toggle({ icon: Icon, label, on, onToggle }) {
  return jsx(Tip, {
    label,
    children: jsx(Button, {
      'aria-label': label,
      'aria-pressed': on,
      onClick: onToggle,
      size: 'icon-compact',
      style: { pointerEvents: 'auto', opacity: on ? 1 : 0.45 },
      type: 'button',
      variant: 'ghost',
      children: jsx(Icon, { size: 16 })
    })
  })
}

/** Whether this is a new chat. `landing` only says so for a centred one; any other reports the same
 *  as a chat that is still resuming, which the pane tells apart: that one is stored or loading. */
function useDraft({ landing, sessionId }, layerRef) {
  const unclear = !landing && !sessionId
  const [draft, setDraft] = useState(false)
  useLayoutEffect(() => {
    const surface = layerRef.current.closest('[data-chat-surface]')
    if (!unclear || !surface) {
      return
    }
    const read = () =>
      setDraft(!surface.dataset.composerConversation && !surface.querySelector('[data-slot="transcript-placeholder"]'))
    read()
    const observer = new MutationObserver(read)
    observer.observe(surface, { attributeFilter: ['data-composer-conversation'] })
    const thread = surface.querySelector('[data-slot="thread"]')
    if (thread) {
      observer.observe(thread, { childList: true, subtree: true })
    }
    return () => {
      observer.disconnect()
      setDraft(false)
    }
  }, [layerRef, unclear])
  return landing || (unclear && draft)
}

function Winter({ inChats, inNewChat, toggle }) {
  const newChatOn = useValue(inNewChat)
  const chatsOn = useValue(inChats)
  const t = usePluginI18n(ID)
  const layerRef = useRef(null)
  const { landing, sessionId } = useChatOverlay()
  const draft = useDraft({ landing, sessionId }, layerRef)
  // A chat without an id is still resuming: whose snow it is shows in a moment.
  const live = Boolean(sessionId) && !draft
  const on = draft ? newChatOn : live && chatsOn
  const reported = useChatOverlay(on && live ? LIVE_DRIFT + 8 : 0)
  const chat = useMemo(() => ({ ...reported, landing: draft }), [draft, reported])
  // Whoever never asked for snow gets one button in a new chat, and nothing in a running one.
  const wanted = newChatOn || chatsOn

  return jsxs('div', {
    ref: layerRef,
    style: { position: 'absolute', inset: 0 },
    children: [
      on && jsx(Snow, { chat }, `${chat.sessionId}|${draft}`),
      jsxs('div', {
        style: { position: 'absolute', top: 8, right: 8, display: 'flex', gap: 2 },
        children: [
          draft &&
            jsx(Toggle, { icon: icons.Snowflake, label: t('newChat'), on: newChatOn, onToggle: () => toggle(inNewChat, 'newChat') }),
          wanted &&
            jsx(Toggle, {
              icon: draft ? icons.MessageCircle : icons.Snowflake,
              label: t('chats'),
              on: chatsOn,
              onToggle: () => toggle(inChats, 'chats')
            })
        ]
      })
    ]
  })
}

function Season(props) {
  return useValue(props.allYear) || inSeason(new Date()) ? jsx(Winter, props) : null
}

function Settings({ allYear, inChats, inNewChat, toggle }) {
  const t = usePluginI18n(ID)
  return jsxs(Fragment, {
    children: [
      jsx(ToggleRow, { label: t('newChat'), checked: useValue(inNewChat), onChange: () => toggle(inNewChat, 'newChat') }),
      jsx(ToggleRow, { label: t('chats'), checked: useValue(inChats), onChange: () => toggle(inChats, 'chats') }),
      jsx(ToggleRow, {
        label: t('allYear'),
        description: t('season'),
        checked: useValue(allYear),
        onChange: () => toggle(allYear, 'allYear')
      })
    ]
  })
}

export default {
  id: ID,
  name: 'Winter Mode',
  description: 'Snow in the chat pane from 1 December to 6 January, every year.',
  register(ctx) {
    ctx.i18n.register({
      en: {
        newChat: 'Snow in new chats',
        chats: 'Snow in running chats',
        allYear: 'Snow all year',
        season: 'Otherwise it comes on 1 December and leaves after 6 January, every year.'
      },
      de: {
        newChat: 'Schnee in neuen Chats',
        chats: 'Schnee in laufenden Chats',
        allYear: 'Das ganze Jahr Schnee',
        season: 'Sonst kommt er jedes Jahr am 1. Dezember und geht nach dem 6. Januar.'
      }
    })
    const inNewChat = atom(ctx.storage.get('newChat', false))
    const inChats = atom(ctx.storage.get('chats', false))
    const allYear = atom(ctx.storage.get('allYear', false))
    const toggle = (state, key) => {
      state.set(!state.get())
      ctx.storage.set(key, state.get())
    }
    const props = { allYear, inChats, inNewChat, toggle }
    ctx.register({ id: 'snow', area: CHAT_OVERLAY_AREA, render: () => jsx(Season, props) })
    ctx.onDispose(() => snowfalls.clear())
    ctx.registerSettingsPage?.({ id: 'settings', title: 'Winter Mode', render: () => jsx(Settings, props) })
  }
}
