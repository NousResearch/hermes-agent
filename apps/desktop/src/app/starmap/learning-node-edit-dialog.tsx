import { CodeEditor } from '@/components/chat/code-editor'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'

export interface LearningNodeEditing {
  content: string
  id: string
  label: string
}

interface LearningNodeEditDialogProps {
  editing: LearningNodeEditing | null
  error: null | string
  filePath: string
  labels: { cancel: string; save: string; saving: string; title: (label: string) => string }
  onCancel: () => void
  onChange: (content: string) => void
  onSave: () => void
  saving: boolean
}

/** The one editor for a Journey node's text (a skill's SKILL.md or one memory entry). The Journey
 *  context menu and the agent page's What I know about you page both open it. */
export function LearningNodeEditDialog({
  editing,
  error,
  filePath,
  labels,
  onCancel,
  onChange,
  onSave,
  saving
}: LearningNodeEditDialogProps) {
  return (
    <Dialog onOpenChange={value => !value && !saving && onCancel()} open={Boolean(editing)}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>{editing ? labels.title(editing.label) : ''}</DialogTitle>
        </DialogHeader>
        <div className="h-80">
          {editing && (
            <CodeEditor
              filePath={filePath}
              framed
              initialValue={editing.content}
              key={editing.id}
              onCancel={() => !saving && onCancel()}
              onChange={onChange}
              onSave={onSave}
            />
          )}
        </div>
        {error ? <p className="text-xs text-destructive">{error}</p> : null}
        <DialogFooter>
          <Button disabled={saving} onClick={onCancel} type="button" variant="ghost">
            {labels.cancel}
          </Button>
          <Button disabled={saving} onClick={onSave}>
            {saving ? labels.saving : labels.save}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
