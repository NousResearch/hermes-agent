/**
 * Greeting pools for the pet companion chatbox (G1).
 *
 * Greetings are persona CONTENT, never model-generated: a curated pool picked by
 * small deterministic rules (first open of the day, hour band, session busy),
 * following the speech bubble's existing random-no-immediate-repeat `pick()`
 * pattern (components/pet/pet-bubble.tsx SPECS). Per-pet greeting overrides and
 * locale variants arrive with the multi-pet phase (G2/G6) — this module is the
 * default pool + the selection seam they will override.
 */

export interface GreetingContext {
  /** First chatbox open of the calendar day (see hasGreetedToday/markGreetedToday). */
  firstOpenOfDay: boolean
  /** Local hour 0-23 of the open. */
  hour: number
  /** The agent is mid-work when the chatbox opens. */
  sessionBusy: boolean
}

export interface GreetingPool {
  firstOpenMorning: readonly string[]
  firstOpenAfternoon: readonly string[]
  firstOpenEvening: readonly string[]
  busy: readonly string[]
  general: readonly string[]
}

export const DEFAULT_PET_GREETINGS: GreetingPool = {
  firstOpenMorning: [
    'Morning! I just settled in beside your chat — what are we building today?',
    'Good morning! Fresh day, fresh session — I am right here if you need me.',
    'Up early? I like it. The desk is warm and the terminal is already humming.',
    'Morning, morning! First time opening me today — I saved you the comfy pixel corner.'
  ],
  firstOpenAfternoon: [
    'Afternoon! Back for more? I kept the session warm.',
    'Hey, good afternoon — first hello today. What is on the screen?',
    'The break is over and here I am. What are we working on?',
    'Afternoon check-in! I have been guarding your tabs since morning.'
  ],
  firstOpenEvening: [
    'Evening! Long day? I am here if anything is still untangled.',
    'Hey night owl — first open today. The terminal glow suits us.',
    'Good evening! Whatever is still running, I will keep an eye on it.',
    'Evening. I hope the build behaved today — tell me if it did not.'
  ],
  busy: [
    'Shh — the agent is mid-thought. Ask me anything and I will flag the answer when it lands.',
    'We are in the middle of something! I will keep watch and tell you how it goes.',
    'Working gears turning... I am right here between keystrokes.',
    'Mid-task! Hang on — I am listening to the terminal too.'
  ],
  general: [
    'Hey! You clicked me for a reason — what is up?',
    'Hi! Ask me about this session and I will explain what I see.',
    'Oh, hi! Your desk pet at your service. What do you need?',
    'Hey hey! The session is right where you left it — want a walkthrough?',
    'You rang? I can explain what the agent is up to, if you like.',
    'Hello! I have been watching the work — ask away.'
  ]
}

/** Random pick that never repeats the previous one (the bubble's `pick()` contract, guarded). */
let lastPick = ''

function pickNoRepeat(lines: readonly string[]): string {
  if (lines.length === 0) {
    return ''
  }

  if (lines.length === 1) {
    return lines[0] ?? ''
  }

  let next = lastPick
  let guard = 0
  while (next === lastPick && guard++ < 16) {
    next = lines[Math.floor(Math.random() * lines.length)] ?? ''
  }

  lastPick = next
  return next
}

/** The greeting for an open: first-open-of-day (hour-banded) beats busy beats general. */
export function pickPetGreeting(ctx: GreetingContext, pool: GreetingPool = DEFAULT_PET_GREETINGS): string {
  let subset: readonly string[]

  if (ctx.firstOpenOfDay) {
    subset = ctx.hour >= 5 && ctx.hour < 12 ? pool.firstOpenMorning
      : ctx.hour >= 12 && ctx.hour < 18 ? pool.firstOpenAfternoon
        : pool.firstOpenEvening
  } else if (ctx.sessionBusy) {
    subset = pool.busy
  } else {
    subset = pool.general
  }

  return pickNoRepeat(subset)
}

/** "First open of the day" tracker — a date string in localStorage, the pet-roam pattern. */
const GREETED_KEY = '***'

function todayKey(now: Date): string {
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`
}

export function hasGreetedToday(now: Date = new Date()): boolean {
  try {
    return window.localStorage.getItem(GREETED_KEY) === todayKey(now)
  } catch {
    return false
  }
}

export function markGreetedToday(now: Date = new Date()): void {
  try {
    window.localStorage.setItem(GREETED_KEY, todayKey(now))
  } catch {
    // Storage unavailable: the greeting simply shows again next open. Never throw on chat open.
  }
}