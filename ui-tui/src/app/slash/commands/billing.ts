import type { SlashCommand } from '../types.js'

import { subscriptionCommands } from './subscription.js'
import { topupCommands } from './topup.js'

const [topup] = topupCommands
const [subscription] = subscriptionCommands

/** `/billing` = /topup's overview; `/billing topup` = /topup; `/billing upgrade` = /subscription. */
export const billingCommands: SlashCommand[] = [
  {
    help: 'Your Nous balance and plan — `topup` adds credits, `upgrade` changes your plan',
    name: 'billing',
    run: (arg, ctx, cmd) => {
      const target = arg.trim().split(/\s+/)[0]?.toLowerCase() === 'upgrade' ? subscription : topup

      target?.run('', ctx, cmd)
    }
  }
]
