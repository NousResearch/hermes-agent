import { t } from '../../../i18n/runtime.js'
import { patchOverlayState } from '../../overlayStore.js'
import type { SlashCommand } from '../types.js'

/** `/vault add` opens the multi-field vault form; the form writes through `vault.add`. */
export const vaultCommand: SlashCommand = {
  name: 'vault',
  help: '/vault add — store a login in the vault',
  usage: '/vault add',
  run(arg, ctx) {
    const sub = arg.trim().split(/\s+/)[0] ?? ''

    if (sub && sub !== 'add') {
      ctx.transcript.sys(t('vaultForm.usage'))

      return
    }

    patchOverlayState({ vaultForm: true })
  }
}
