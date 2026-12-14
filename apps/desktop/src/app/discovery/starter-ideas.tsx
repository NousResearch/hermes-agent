import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { $checkInDue } from '@/store/check-in'
import { $exampleTasks, $landingMoment, dismissExampleTask, hideExampleTasks } from '@/store/starter-ideas'
import { $signUpRequired } from '@/store/visitor-access'

import { type ComposerTarget, requestComposerFocus, requestComposerInsert } from '../chat/composer/focus'

import { CheckIn } from './check-in'
import { useFirstTimeCopy } from './first-time-copy'

interface LandingProps {
  /** The composer the greeting's check-in is sent through, as if typed there. */
  target: ComposerTarget
}

/**
 * What a newcomer's empty chat says above the composer ($landingMoment): "Welcome to Hermes Agent"
 * before a first task (18695:18388; "Welcome to Hermes Portal" where sign up is required), "Welcome
 * back." after one (C4, C5), "Good to see you again." after a month away (C8). The check-in takes its
 * place while it is due (C7). The app knows no one's name, so it is never "Welcome back, [name]"
 * (18732:32622). Example tasks the person asked for from the tray sit under the heading.
 */
export function LandingGreeting({ target }: LandingProps) {
  const moment = useStore($landingMoment)
  const checkIn = useStore($checkInDue)
  const signUpRequired = useStore($signUpRequired)
  const copy = useFirstTimeCopy()

  if (!moment) {
    return null
  }

  if (checkIn && moment !== 'first') {
    return (
      <div className="discovery-landing-greeting">
        <CheckIn target={target} />
      </div>
    )
  }

  const heading = {
    first: {
      title: signUpRequired ? copy.landing.titlePortal : copy.landing.title,
      line: copy.landing.subtitleRetired
    },
    back: { title: copy.landing.back, line: copy.landing.subtitleRetired },
    away: { title: copy.landing.awayTitle, line: copy.landing.awayLine }
  }[moment]

  return (
    <div className="discovery-landing-greeting" data-moment={moment}>
      <div className="discovery-landing-heading">
        <h1 className="discovery-welcome-title">{heading.title}</h1>
        <p className="discovery-landing-subtitle">{heading.line}</p>
      </div>
      <ExampleTasks target={target} />
    </div>
  )
}

/**
 * The example tasks, only once asked for (rules in store/starter-ideas.ts). Picking one puts its text
 * in the composer to edit, and sends nothing; its × retires that one for good; Hide examples puts the
 * row away. With the Welcome screen off there is no greeting, so the row stands alone above the
 * composer: asking for examples from the tray must still show them.
 */
export function ExampleTasks({ target }: LandingProps) {
  const examples = useStore($exampleTasks)
  const copy = useFirstTimeCopy().landing

  if (examples.length === 0) {
    return null
  }

  return (
    <div className="discovery-examples" data-slot="example-tasks">
      <ul aria-label={copy.examplesLabel} className="discovery-examples-list">
        {examples.map(id => (
          <li className="discovery-example" data-example={id} key={id}>
            <Button
              className="discovery-example-pick"
              onClick={() => {
                requestComposerInsert(copy.examples[id].text, { target })
                requestComposerFocus(target)
              }}
              variant="secondary"
            >
              {copy.examples[id].label}
            </Button>
            <Button
              aria-label={`${copy.dismissExample}: ${copy.examples[id].label}`}
              className="discovery-example-dismiss"
              onClick={() => dismissExampleTask(id)}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon aria-hidden name="close" />
            </Button>
          </li>
        ))}
      </ul>
      <Button className="discovery-ideas-toggle" onClick={hideExampleTasks} size="inline" variant="text">
        {copy.hideExamples}
      </Button>
    </div>
  )
}
