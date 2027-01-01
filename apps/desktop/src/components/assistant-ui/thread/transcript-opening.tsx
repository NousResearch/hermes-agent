import { type BranchForkInfo, BranchForkMarker } from './fork-marker'
import { VoiceCallLines } from './voice-spoken-lines'

/** What opens the transcript, above its first row: an empty branch's fork marker, and what a
 *  voice call said in the chat before its first prompt (`callLines`: that prompt is on screen). */
export function TranscriptOpening({
  callLines,
  fork,
  renderEmpty
}: {
  callLines: boolean
  fork: BranchForkInfo | null
  renderEmpty: boolean
}) {
  return (
    <>
      <BranchForkMarker fork={fork} visible={renderEmpty} />
      {callLines && <VoiceCallLines />}
    </>
  )
}
