import type { SlashCommand } from '../types.js'

const usage = 'usage: /images [list | remove <n> | clear]'

const imageCount = (n: number) => `${n} image${n === 1 ? '' : 's'}`

/**
 * The images the submitted draft was carrying, numbered the way their `[[ Image N ]]` chips read.
 *
 * Both listing and dropping work from that list rather than asking the gateway what it has staged:
 * the chips are exactly what the user can see, and `image.detach` — already shipped everywhere —
 * is how one leaves the session's staged set. That keeps the command working against a gateway
 * that knows nothing about it.
 */
export const imagesCommands: SlashCommand[] = [
  {
    help: 'list, remove or clear images waiting to be sent',
    name: 'images',
    usage: '[list|remove <n>|clear]',
    run: (arg, ctx) => {
      const sys = ctx.transcript.sys
      const pending = ctx.images ?? []
      const parts = arg.trim().split(/\s+/).filter(Boolean)
      const sub = (parts[0] ?? 'list').toLowerCase()

      const detach = (path: string) => {
        if (ctx.sid) {
          void ctx.gateway.gw.request('image.detach', { path, session_id: ctx.sid }).catch(() => undefined)
        }
      }

      if (sub === 'list') {
        if (!pending.length) {
          return sys('no images attached')
        }

        sys(`attached images (${pending.length}):`)
        pending.forEach((path, index) => sys(`${index + 1}. ${path}`))

        return
      }

      if (sub === 'clear') {
        if (!pending.length) {
          return sys('no images attached')
        }

        pending.forEach(path => detach(path))

        return sys(`cleared ${imageCount(pending.length)}`)
      }

      if (sub === 'remove') {
        const index = Number.parseInt(parts[1] ?? '', 10)

        if (!Number.isInteger(index) || index < 1) {
          return sys(usage)
        }

        const path = pending[index - 1]

        if (!path) {
          return sys(`no attached image #${index}`)
        }

        detach(path)

        return sys(`removed image #${index}`)
      }

      sys(usage)
    }
  }
]
