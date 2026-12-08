import type { SlashCommand } from '../types.js'

const usage = 'usage: /images [list | remove <n> | clear]'

const imageCount = (n: number) => `${n} image${n === 1 ? '' : 's'}`

/**
 * The images the DRAFT is carrying, numbered the way their `[[ Image N ]]` chips read.
 *
 * This command deliberately runs without clearing the composer (see the `images` branch in
 * `useSubmission`): clearing it first would delete the chips it is meant to report and leave the
 * gateway staging files the user can no longer see — the silent-send bug this work exists to close.
 * So it reads and edits the live draft through the composer, and `image.detach` — already shipped
 * everywhere — is how a dropped image leaves the session's staged set.
 */
export const imagesCommands: SlashCommand[] = [
  {
    help: 'list, remove or clear images waiting to be sent',
    name: 'images',
    usage: '[list|remove <n>|clear]',
    run: (arg, ctx) => {
      const sys = ctx.transcript.sys
      const pending = ctx.composer.pendingImages()
      const parts = arg.trim().split(/\s+/).filter(Boolean)
      const sub = (parts[0] ?? 'list').toLowerCase()

      if (sub === 'list') {
        if (!pending.length) {
          return sys('no images attached')
        }

        sys(`attached images (${pending.length}):`)
        pending.forEach((image, index) => sys(`${index + 1}. ${image.path}`))

        return
      }

      if (sub === 'clear') {
        const cleared = ctx.composer.clearImages()

        if (!cleared) {
          return sys('no images attached')
        }

        return sys(`cleared ${imageCount(cleared)}`)
      }

      if (sub === 'remove') {
        const index = Number.parseInt(parts[1] ?? '', 10)

        if (!Number.isInteger(index) || index < 1) {
          return sys(usage)
        }

        if (!pending[index - 1]) {
          return sys(`no attached image #${index}`)
        }

        ctx.composer.removeImageAt(index - 1)

        return sys(`removed image #${index}`)
      }

      sys(usage)
    }
  }
]
