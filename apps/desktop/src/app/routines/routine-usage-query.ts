import { queryClient } from '@/lib/query-client'

/** Every read of a routine's recorded spend (its runs' header, the sheet's pace, Settings ▸ Usage)
 *  lives under this key, so one refresh reaches all of them. */
export const ROUTINE_USAGE_QUERY = 'routine-usage'

/** Re-read every routine spend figure on screen: a run started or settled, or the user asked. */
export function refreshRoutineUsage() {
  return queryClient.invalidateQueries({ queryKey: [ROUTINE_USAGE_QUERY] })
}
