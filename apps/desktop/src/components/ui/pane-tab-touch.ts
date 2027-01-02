import { type MouseEvent, type PointerEvent, useEffect, useRef, useState } from 'react'

/** A second tap this soon after the first and this near it is a double-tap. */
const DOUBLE_TAP = { ms: 500, px: 24 }

const isFinger = ({ pointerType }: PointerEvent) => pointerType === 'touch' || pointerType === 'pen'

/** Keeps a tap that opens a tab from closing it. A tap hovers the tab only after its press, so the close
 *  button shows up under the finger and gets the click of a press on the tab. */
export function usePaneTabTouch(active: boolean) {
  const closePressed = useRef(false)
  const tabPress = useRef({ at: -Infinity, down: false, x: 0 })
  const [touched, setTouched] = useState(false)

  useEffect(() => (active ? () => setTouched(false) : undefined), [active])

  return {
    /** Whether a click on the button began there. A screen reader's has no press: its detail is 0. */
    closes: (event: MouseEvent) => event.detail === 0 || closePressed.current,
    onClosePress: (event: PointerEvent) => {
      const { at, x } = tabPress.current
      tabPress.current.down = false
      // A double-tap where the button shows up opens the tab and doesn't close it.
      closePressed.current =
        !isFinger(event) || event.timeStamp - at > DOUBLE_TAP.ms || Math.abs(event.clientX - x) > DOUBLE_TAP.px
    },
    onPress: (event: PointerEvent) => {
      closePressed.current = false
      tabPress.current = { at: event.timeStamp, down: true, x: event.clientX }
    },
    /** Only for a press on the tab: a release on the button must not restart the wait. A touch that scrolls
     *  the row is cancelled and never gets here. */
    onRelease: (event: PointerEvent) => {
      if (tabPress.current.down) {
        tabPress.current.at = event.timeStamp
        setTouched(isFinger(event))
      }
    },
    /** A finger opened the tab in front, so it shows its button. The hover can't tell: once a mouse is
     *  connected, the browser takes it back after each tap. */
    touched: active && touched
  }
}
