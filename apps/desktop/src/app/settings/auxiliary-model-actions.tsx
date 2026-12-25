import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'

interface AuxiliaryModelActionsProps {
  applying: boolean
  canReset: boolean
  loading: boolean
  onRefresh: () => void
  onReset: () => void
  portal: boolean
  refreshing: boolean
}

/** Settings › Models › Auxiliary models header actions: fetch live model lists, or reset every task to main. */
export function AuxiliaryModelActions({
  applying,
  canReset,
  loading,
  onRefresh,
  onReset,
  portal,
  refreshing
}: AuxiliaryModelActionsProps) {
  const { t } = useI18n()
  const disabled = applying || loading || refreshing

  return (
    <div className="flex items-center gap-1.5">
      <Button disabled={disabled} onClick={onRefresh} size="sm" variant={portal ? 'ghost' : 'text'}>
        {refreshing && <Loader2 className="animate-spin" />}
        {t.shell.modelMenu.refreshModels}
      </Button>
      <Button
        disabled={!canReset || disabled}
        onClick={onReset}
        size="sm"
        variant={portal ? 'secondary' : 'textStrong'}
      >
        {t.settings.model.resetAllToMain}
      </Button>
    </div>
  )
}
