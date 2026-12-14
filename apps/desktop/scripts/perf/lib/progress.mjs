// What the user SAW during one turn, as content-free durations from submit.
//
//   ack_ms          first paint of the new turn: the user's own message, a "Waiting for …" row,
//                   a timer. Proof the app heard the user, not proof of progress.
//   evidence_ms     first paint containing text only this turn's work can produce (the tool row
//                   naming the replayed command, or the answer). Placeholders never count.
//   final_ms        first paint showing the complete answer.
//   generation_ms   when the model finished the answer (from the provider's log), if known.
//   paint_lag_ms    final_ms - generation_ms: a finished answer waiting to reach the screen,
//                   reported apart from generation so a stalled delivery never reads as a slow model.
//   blank_frames    frames after the acknowledgement in which the new turn vanished again.
//
// `frames` are samples of the NEW turn only: { at, text } with `at` in epoch ms and `text` the
// turn's visible text ('' when it is not on screen). The text never leaves this function.

export function progressTimeline(frames, { submitAt, evidence, answer, generationDoneAt = null }) {
  if (!evidence.length || evidence.some(e => !e)) {
    throw new Error('progressTimeline needs non-empty evidence markers')
  }

  const since = at => Math.round(at - submitAt)
  const after = frames.filter(f => f.at >= submitAt)
  const ack = after.find(f => f.text.trim())
  const proof = after.find(f => evidence.some(e => f.text.includes(e)))
  const final = after.find(f => f.text.includes(answer))
  const blankFrames = ack ? after.filter(f => f.at > ack.at && (!final || f.at < final.at) && !f.text.trim()).length : 0
  const finalMs = final ? since(final.at) : null
  const generationMs = generationDoneAt === null ? null : since(generationDoneAt)

  return {
    ack_ms: ack ? since(ack.at) : null,
    evidence_ms: proof ? since(proof.at) : null,
    final_ms: finalMs,
    generation_ms: generationMs,
    paint_lag_ms: finalMs === null || generationMs === null ? null : Math.max(0, finalMs - generationMs),
    blank_frames: blankFrames
  }
}
