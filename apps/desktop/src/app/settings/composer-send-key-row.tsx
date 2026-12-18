import { useStore } from '@nanostores/react'

import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import { formatCombo } from '@/lib/keybinds/combo'
import { $composerSendKey, type ComposerSendKey, setComposerSendKey } from '@/store/composer-send-key'

import { ListRow } from './primitives'

/** The words a shortcut search matches this row by, beyond its own copy. */
const SEARCH_TERMS = ['send', 'enter', 'newline', 'return']

export function composerSendKeyMatches(needle: string, title: string): boolean {
  return [title, ...SEARCH_TERMS].some(text => text.toLowerCase().includes(needle))
}

/** Keyboard Shortcuts → Send messages with: Enter, ⌘/Ctrl+Enter, or only the Send button. */
export function ComposerSendKeyRow() {
  const { t } = useI18n()
  const copy = t.keybinds.sendKey
  const sendKey = useStore($composerSendKey)

  const options: { id: ComposerSendKey; label: string }[] = [
    { id: 'enter', label: formatCombo('enter') },
    { id: 'mod+enter', label: formatCombo('mod+enter') },
    { id: 'none', label: copy.buttonOnly }
  ]

  return (
    <ListRow
      action={<SegmentedControl onChange={setComposerSendKey} options={options} sizing="content" value={sendKey} />}
      description={copy.description[sendKey === 'mod+enter' ? 'modEnter' : sendKey](formatCombo('mod+enter'))}
      id="keybinds-composer-send-key"
      title={copy.title}
    />
  )
}
