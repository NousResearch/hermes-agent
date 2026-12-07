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

      // The reply is the only proof the gateway dropped anything: `detached: false` means the
      // path was not staged in that session, and a failure means it may still be sent.
      const detach = (image: { path: string; sid?: string }) => {
        const target = image.sid ?? ctx.sid

        if (!target) {
          return Promise.resolve(false)
        }

        return ctx.gateway.gw
          .request<{ detached?: boolean }>('image.detach', { path: image.path, session_id: target })
          .then(reply => reply?.detached !== false)
          .catch(() => false)
      }

      if (sub === 'list') {
        if (!pending.length) {
          return sys('no images attached')
        }

        sys(`attached images (${pending.length}):`)
        pending.forEach((image, index) => sys(`${index + 1}. ${image.path}`))

        return
      }

      if (sub === 'clear') {
        if (!pending.length) {
          return sys('no images attached')
        }

        void Promise.all(pending.map(detach)).then(results => {
          const dropped = results.filter(Boolean).length
          const failed = results.length - dropped

          if (dropped) {
            sys(`cleared ${imageCount(dropped)}`)
          }

          if (failed) {
            sys(`could not drop ${imageCount(failed)} — it may still be sent`)
          }
        })

        return
      }

      if (sub === 'remove') {
        const index = Number.parseInt(parts[1] ?? '', 10)

        if (!Number.isInteger(index) || index < 1) {
          return sys(usage)
        }

        const image = pending[index - 1]

        if (!image) {
          return sys(`no attached image #${index}`)
        }

        void detach(image).then(dropped => {
          sys(dropped ? `removed image #${index}` : `could not drop image #${index} — it may still be sent`)
        })

        return
      }

      sys(usage)
    }
  }
]
