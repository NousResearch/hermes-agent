import { t } from '../../../i18n/runtime.js'
import type { SlashCommand } from '../types.js'

import { subscriptionCommands } from './subscription.js'
import { topupCommands } from './topup.js'

const [topup] = topupCommands
const [subscription] = subscriptionCommands

// A Map, not an object literal: `/billing constructor` must not resolve an inherited property.
const ROUTES = new Map<string, SlashCommand | undefined>([
  ['', topup],
  ['topup', topup],
  ['upgrade', subscription]
])

/** `/billing` and `/billing topup` open the balance overview; `/billing upgrade` opens the plan picker.
 *  The topup and subscription handlers are reached only through here (their bare names are retired). */
export const billingCommands: SlashCommand[] = [
  {
    help: 'Your Nous balance and plan — `topup` adds credits, `upgrade` changes your plan',
    name: 'billing',
    run: (arg, ctx, cmd) => {
      const target = ROUTES.get(arg.trim().split(/\s+/)[0]?.toLowerCase() ?? '')

      if (!target) {
        ctx.transcript.sys(t('slashCmd.topup.billingUsage'))

        return
      }

      target.run('', ctx, cmd)
    }
  }
]
