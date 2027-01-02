import { hermesApiAs, type ResolvedOwner } from '@/api/client'
import { hermesApi } from '@/hermes'
import { blobToDataUrl } from '@/lib/base64'

/** How long finished words wait for a check that is still running. */
export const SPEECH_CHECK_GRACE_MS = 250

const REQUEST_TIMEOUT_MS = 5_000

/** True only when the owner's machine is sure that nobody speaks in the clip. An older machine without the
 *  check, one that cannot tell, and a failed request are all false. */
async function nobodySpoke(audio: Blob, owner?: ResolvedOwner): Promise<boolean> {
  try {
    const request = {
      path: '/api/audio/speech-check',
      method: 'POST',
      body: { data_url: await blobToDataUrl(audio), mime_type: audio.type },
      timeoutMs: REQUEST_TIMEOUT_MS
    }

    const answer = await (owner
      ? hermesApiAs<{ speech?: boolean | null }>(owner, request)
      : hermesApi<{ speech?: boolean | null }>(request))

    return answer?.speech === false
  } catch {
    return false
  }
}

/**
 * The provider's words for a hands-free take, or '' when nobody spoke in it: speech engines write a sentence
 * for room noise, and the voice loop would send it as the user's turn. The check runs beside the provider's
 * request, so words only ever wait `SPEECH_CHECK_GRACE_MS` for it, and go through when it has no answer.
 */
export async function unlessNobodySpoke(
  words: Promise<null | string>,
  audio: Blob,
  owner?: ResolvedOwner
): Promise<null | string> {
  const silent = nobodySpoke(audio, owner)
  const text = await Promise.race([words, silent.then(sure => (sure ? '' : words))])

  if (!text) {
    return text
  }

  let timer: ReturnType<typeof setTimeout> | undefined

  const grace = new Promise<false>(resolve => {
    timer = setTimeout(() => resolve(false), SPEECH_CHECK_GRACE_MS)
  })

  const drop = await Promise.race([silent, grace])
  clearTimeout(timer)

  return drop ? '' : text
}
