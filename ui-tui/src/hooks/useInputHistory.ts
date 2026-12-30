import * as inputHistory from '@hermes/shared/prompt-history'
import { useRef, useState } from 'react'

import type { ComposerToken } from '../app/interfaces.js'

export function useInputHistory() {
  const historyRef = useRef<string[]>(inputHistory.load())
  const [historyIdx, setHistoryIdx] = useState<number | null>(null)
  const historyDraftRef = useRef('')
  const historyDraftTokensRef = useRef<{ sid: null | string; tokens: ComposerToken[] }>({ sid: null, tokens: [] })

  return { historyRef, historyIdx, setHistoryIdx, historyDraftRef, historyDraftTokensRef, pushHistory: inputHistory.append }
}
