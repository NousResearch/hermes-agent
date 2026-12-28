// What the user SAW during one turn, as content-free durations from submit.
//
//   ack_ms          first paint of the new turn: the user's own message, a "Waiting for …" row,
//                   a timer. Proof the app heard the user, not proof of progress.
//   evidence_ms     first frame showing, in the transcript viewport, text only this turn's work can produce
//                   (the tool row naming the replayed command, or the answer; a frame's `evidence`): mounted
//                   off screen, clipped or covered is not shown. Placeholders never count.
//   final_ms        first paint showing the complete answer in the transcript viewport (a frame's `final`): an
//                   answer painted off screen while the reader looks elsewhere counts once it comes into view.
//   settled_ms      first paint from final_ms on showing the complete answer (in view or not: `painted`, else
//                   `final`) with the chat no longer working.
//   generation_ms   when the model finished the answer (the provider's log, matched by this
//                   turn's own id), if known.
//   paint_lag_ms    final_ms - generation_ms, floored at 0: a finished answer waiting to reach the
//                   screen, reported apart from generation so a stalled delivery never reads as a
//                   slow model.
//   paint_lag_raw_ms the same difference, signed. Negative means the answer painted before the
//                   logged completion: a clock or log offset the floor would otherwise hide.
//   blank_episodes  times the new turn vanished again after it was acknowledged, before the answer.
//   blank_ms        how long it stayed vanished in total (each episode ends at the next sample
//                   showing the turn again).
//
// `frames` are classified in the page, so no transcript text leaves it:
// { at, shown, evidence, final, painted?, working } with `at` in epoch ms, one sample per change of class.

export function progressTimeline(frames, { submitAt, generationDoneAt = null }) {
  const since = at => Math.round(at - submitAt)
  const after = frames.filter(f => f.at >= submitAt)
  const ack = after.find(f => f.shown)
  const proof = after.find(f => f.evidence)
  const final = after.find(f => f.final)
  const settled = final ? after.find(f => f.at >= final.at && (f.painted ?? f.final) && !f.working) : undefined
  const span = ack ? after.filter(f => f.at > ack.at && (!final || f.at < final.at)) : []
  let blankEpisodes = 0
  let blankMs = 0

  span.forEach((f, i) => {
    const previous = i === 0 ? ack : span[i - 1]

    if (f.shown || !previous.shown) {
      return
    }

    blankEpisodes += 1
    const back = after.find(g => g.at > f.at && g.shown)
    blankMs += (back ? back.at : f.at) - f.at
  })

  const finalMs = final ? since(final.at) : null
  const generationMs = generationDoneAt === null ? null : since(generationDoneAt)
  const lagMs = finalMs === null || generationMs === null ? null : finalMs - generationMs

  return {
    ack_ms: ack ? since(ack.at) : null,
    evidence_ms: proof ? since(proof.at) : null,
    final_ms: finalMs,
    settled_ms: settled ? since(settled.at) : null,
    generation_ms: generationMs,
    paint_lag_ms: lagMs === null ? null : Math.max(0, lagMs),
    paint_lag_raw_ms: lagMs,
    blank_episodes: blankEpisodes,
    blank_ms: Math.round(blankMs)
  }
}
