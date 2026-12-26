import './reactive-orb.css'

import { useEffect, useRef } from 'react'

import { createBudgetedLoop } from '@/lib/budgeted-loop'
import type { CopilotOrbState } from '@/lib/copilot-orb-state'
import { cn } from '@/lib/utils'
import { $copilotMicLevel } from '@/store/live-copilot'
import { $voicePlaybackLevel } from '@/store/voice-playback-level'

const PARTICLE_COUNT = 168
const ORB_FPS = 60

export interface ReactiveOrbProps {
  className?: string
  size?: number
  state: CopilotOrbState
}

interface Particle {
  alpha: number
  angle: number
  radius: number
  size: number
  speed: number
  twinkle: number
}

function prefersReducedMotion(): boolean {
  return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)
}

function readCssColor(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim()

  return value || fallback
}

function seedParticles(): Particle[] {
  return Array.from({ length: PARTICLE_COUNT }, (_, index) => {
    const t = index / PARTICLE_COUNT

    return {
      alpha: 0.35 + (index % 7) * 0.08,
      angle: t * Math.PI * 2,
      radius: 0.18 + ((index * 17) % 70) / 100,
      size: 0.7 + (index % 5) * 0.35,
      speed: 0.12 + (index % 9) * 0.03,
      twinkle: (index % 11) * 0.4
    }
  })
}

function paintOrb(
  ctx: CanvasRenderingContext2D,
  particles: Particle[],
  state: CopilotOrbState,
  mic: number,
  playback: number,
  time: number,
  reduced: boolean,
  size: number
) {
  const width = size
  const height = size
  const cx = width / 2
  const cy = height / 2
  const radius = Math.min(width, height) * 0.46
  const gold = readCssColor('--ui-warm', readCssColor('--theme-primary', '#e8b84a'))
  const amber = readCssColor('--theme-primary', '#d4922a')
  const energy = state === 'speaking' ? playback : state === 'listening' ? mic : 0.18
  const paused = state === 'paused'
  const acting = state === 'acting'
  const thinking = state === 'thinking'
  const speaking = state === 'speaking'
  const listening = state === 'listening'
  const breath = reduced ? 0 : Math.sin(time * (acting ? 3.4 : thinking ? 2.2 : 1.1)) * 0.04
  const cloud = radius * (0.72 + breath + (listening ? mic * 0.16 : 0) + (speaking ? playback * 0.22 : 0))
  const swirl = thinking ? 1.8 : acting ? 1.35 : speaking ? 0.9 : listening ? 0.55 : 0.28

  ctx.clearRect(0, 0, width, height)

  const glow = ctx.createRadialGradient(cx, cy, radius * 0.08, cx, cy, radius)
  glow.addColorStop(0, paused ? 'rgba(180, 140, 70, 0.28)' : 'rgba(255, 214, 120, 0.55)')
  glow.addColorStop(0.45, paused ? 'rgba(140, 100, 40, 0.12)' : 'rgba(232, 168, 64, 0.22)')
  glow.addColorStop(1, 'rgba(0, 0, 0, 0)')
  ctx.fillStyle = glow
  ctx.beginPath()
  ctx.arc(cx, cy, radius, 0, Math.PI * 2)
  ctx.fill()

  if (speaking && !reduced) {
    for (let ring = 0; ring < 3; ring += 1) {
      const wave = ((time * 0.7 + ring * 0.28) % 1) * (0.35 + playback * 0.5)
      ctx.strokeStyle = gold
      ctx.globalAlpha = (1 - wave) * (0.18 + playback * 0.35)
      ctx.lineWidth = Math.max(1, width * 0.012)
      ctx.beginPath()
      ctx.arc(cx, cy, radius * (0.42 + wave), 0, Math.PI * 2)
      ctx.stroke()
    }
  }

  ctx.globalAlpha = 1

  for (const particle of particles) {
    if (!reduced) {
      particle.angle += particle.speed * swirl * 0.016
      particle.twinkle += 0.04
    }

    const orbit = cloud * particle.radius * (thinking ? 0.78 : 1)
    const wobble = reduced ? 0 : Math.sin(particle.twinkle) * radius * 0.03
    const x = cx + Math.cos(particle.angle) * (orbit + wobble)
    const y = cy + Math.sin(particle.angle * (thinking ? 1.08 : 1)) * (orbit + wobble)
    const sparkle = 0.45 + energy * 0.55 + (reduced ? 0 : Math.sin(particle.twinkle) * 0.15)

    ctx.globalAlpha = paused ? particle.alpha * 0.35 : Math.min(1, particle.alpha * sparkle)
    ctx.fillStyle = acting ? amber : gold
    ctx.beginPath()
    ctx.arc(x, y, particle.size * (width / 88) * (speaking ? 1 + playback * 0.4 : 1), 0, Math.PI * 2)
    ctx.fill()
  }

  ctx.globalAlpha = paused ? 0.45 : 0.9
  const core = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius * (0.22 + energy * 0.08))
  core.addColorStop(0, paused ? 'rgba(196, 150, 72, 0.7)' : 'rgba(255, 236, 180, 0.95)')
  core.addColorStop(1, 'rgba(232, 168, 64, 0)')
  ctx.fillStyle = core
  ctx.beginPath()
  ctx.arc(cx, cy, radius * 0.28, 0, Math.PI * 2)
  ctx.fill()

  if (paused) {
    ctx.globalAlpha = 0.7
    ctx.strokeStyle = amber
    ctx.lineWidth = Math.max(1.5, width * 0.02)
    ctx.beginPath()
    ctx.arc(cx, cy, radius * 0.78, 0, Math.PI * 2)
    ctx.stroke()
  }

  ctx.globalAlpha = 1
}

/** High-DPI golden particle orb. Reads RMS from stores inside the paint loop so parents stay still. */
export function ReactiveOrb({ className, size = 88, state }: ReactiveOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const stateRef = useRef(state)
  stateRef.current = state

  useEffect(() => {
    const canvas = canvasRef.current

    if (!canvas) {
      return
    }

    const ctx = canvas.getContext('2d')

    if (!ctx) {
      return
    }

    const particles = seedParticles()
    const reduced = prefersReducedMotion()
    const dpr = Math.max(1, window.devicePixelRatio || 1)
    canvas.width = Math.round(size * dpr)
    canvas.height = Math.round(size * dpr)
    canvas.style.width = `${size}px`
    canvas.style.height = `${size}px`
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const draw = (now: number) => {
      paintOrb(
        ctx,
        particles,
        stateRef.current,
        $copilotMicLevel.get(),
        $voicePlaybackLevel.get(),
        now / 1000,
        reduced,
        size
      )
    }

    draw(0)

    if (reduced) {
      return () => {
        ctx.clearRect(0, 0, size, size)
      }
    }

    const loop = createBudgetedLoop(draw, { fps: ORB_FPS })

    return () => {
      loop.dispose()
      ctx.clearRect(0, 0, size, size)
    }
  }, [size])

  return (
    <span
      aria-hidden
      className={cn('reactive-orb', className)}
      data-slot="reactive-orb"
      data-state={state}
      style={{ height: size, width: size }}
    >
      <canvas className="reactive-orb-canvas" ref={canvasRef} />
    </span>
  )
}
