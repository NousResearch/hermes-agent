import { t } from '../../../i18n/runtime.js'
import type { SlashCommand } from '../types.js'

import { subscriptionCommands } from './subscription.js'
import { topupCommands } from './topup.js'

const [topup] = topupCommands
const [subscription] = subscriptionCommands
const ROUTES: Record<string, SlashCommand | undefined> = { '': topup, topup, upgrade: subscription }

/** `/billing` = /topup's overview; `/billing topup` = /topup; `/billing upgrade` = /subscription. */
export const billingCommands: SlashCommand[] = [
  {
    help: 'Your Nous balance and plan — `topup` adds credits, `upgrade` changes your plan',
    name: 'billing',
    run: (arg, ctx, cmd) => {
      const target = ROUTES[arg.trim().split(/\s+/)[0]?.toLowerCase() ?? '']

      if (!target) {
        ctx.transcript.sys(t('slashCmd.topup.billingUsage'))

        return
      }

      target.run('', ctx, cmd)
    }
  }
]
