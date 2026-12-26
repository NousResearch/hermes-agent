/**
 * Renderer-side handle on the main-process SpeechLedger.
 *
 * The ledger itself lives in the MAIN process (single writer, survives reload
 * and restart). This module is the renderer's thin client. Off Electron — or when the
 * bridge call fails — it degrades to an in-memory ledger built from the SAME
 * implementation with an in-memory IO, so a non-Electron surface still behaves
 * at-most-once within its own process rather than going silent.
 */

import type { SpeechLedger } from '@/lib/speech-delivery/types'

import { createSpeechLedger } from '../../electron/speech-ledger'

let fallback: SpeechLedger | null = null

function memoryLedger(): SpeechLedger {
  if (!fallback) {
    let text = ''

    fallback = createSpeechLedger({
      readText: () => {
        throw new Error('in-memory ledger')
      },
      appendLine: line => {
        text += line
      },
      writeText: next => {
        text = next
      },
      pruneDays: 0
    })
  }

  return fallback
}

export function rendererSpeechLedger(): SpeechLedger {
  const bridge = typeof window !== 'undefined' ? window.hermesDesktop?.speechLedger : undefined

  if (!bridge) {
    return memoryLedger()
  }

  return {
    cursor: turnId => bridge.cursor(turnId).catch(() => memoryLedger().cursor(turnId)),
    commit: async entry => {
      try {
        await bridge.commit(entry)
      } catch {
        await memoryLedger().commit(entry)
      }
    },
    bind: async (pendingTurnId, turnId) => {
      try {
        await bridge.bind({ pendingTurnId, turnId })
      } catch {
        await memoryLedger().bind(pendingTurnId, turnId)
      }
    },
    claim: async (turnId, windowId) => {
      try {
        return await bridge.claim({ turnId, windowId })
      } catch {
        return memoryLedger().claim(turnId, windowId)
      }
    },
    release: async (windowId, turnId) => {
      try {
        await bridge.release?.({ turnId, windowId })
      } catch {
        await memoryLedger().release?.(windowId, turnId)
      }
    },
    halt: async turnId => {
      try {
        await bridge.halt(turnId)
      } catch {
        await memoryLedger().halt(turnId)
      }
    },
    orphans: async withinMs => {
      try {
        return (await bridge.orphans?.(withinMs)) ?? []
      } catch {
        return []
      }
    },
    played: async withinMs => {
      try {
        return (await bridge.played?.(withinMs)) ?? []
      } catch {
        return []
      }
    }
  }
}
