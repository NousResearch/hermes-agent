import { notePetAsk } from '@/store/pet-ask'
import { appendPetChat } from '@/store/pet-chat'

/**
 * The slice of the gateway `sendPetQuestion` needs: a call signature, not a
 * generic one — a fully generic `<T>(…) => Promise<T>` is unsatisfiable by
 * test mocks (vitest's `Mock<>` wrapper can't pair symbolic `T`s), while the
 * real generic `GatewayRequester` erases cleanly onto `Promise<unknown>`.
 */
export type PetRequestGateway = (method: string, params?: Record<string, unknown>) => Promise<unknown>

/**
 * The one place that owns the companion-question wire: `prompt.btw` with the
 * pet persona flag, the registry note that marks the `btw.complete` answer for
 * the bubble echo + companion-thread append, and the user-side thread row.
 * Both entry points — the `/pet ask` slash path and the chatbox input — go
 * through here, so history and registry behavior cannot drift between them.
 */
export async function sendPetQuestion(
  requestGateway: PetRequestGateway,
  sessionId: string,
  question: string
): Promise<{ ok: true; taskId?: string } | { ok: false; error: string }> {
  const sid = sessionId.trim()

  if (!sid) {
    return { ok: false, error: 'open a chat session first' }
  }

  try {
    const result = (await requestGateway('prompt.btw', {
      session_id: sid,
      text: question,
      persona: 'pet'
    })) as { task_id?: string }

    if (result.task_id) {
      notePetAsk(result.task_id)
    }

    // Thread row only on a successful send: a failed question leaves no phantom
    // user message behind. The pet answer is appended by the btw.complete
    // handler (gateway-event/status.ts) when it consumes the noted task id.
    appendPetChat(sid, { role: 'user', text: question })

    return { ok: true, taskId: result.task_id }
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) }
  }
}