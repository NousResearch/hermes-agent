import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'

import { useAgentOverviewCopy } from './overview-copy'

/** Leaving Instructions with an unsaved draft: the safe answer is focused, Esc keeps editing, and
 *  the destructive answer is the one danger-solid action on the page. */
export function LeaveInstructionsDialog({
  onDiscard,
  onKeepEditing,
  open
}: {
  onDiscard: () => void
  onKeepEditing: () => void
  open: boolean
}) {
  const copy = useAgentOverviewCopy()

  return (
    <Dialog onOpenChange={value => !value && onKeepEditing()} open={open}>
      <DialogContent className="agent-leave-dialog max-w-md" showCloseButton={false}>
        <DialogHeader>
          <DialogTitle>{copy.instructionsLeaveTitle}</DialogTitle>
          <DialogDescription>{copy.instructionsLeaveDescription}</DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button autoFocus onClick={onKeepEditing} variant="secondary">
            {copy.keepEditing}
          </Button>
          <Button className="agent-discard-button" onClick={onDiscard} variant="destructive">
            {copy.discardChanges}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
