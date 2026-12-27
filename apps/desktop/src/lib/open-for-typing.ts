import { flushSync } from 'react-dom'

/**
 * Opens something the user is about to type into, with its box on screen and focused before the key
 * press that opened it ends. The browser hands the next key to whatever has focus by then, so even
 * letters typed without a pause reach the box, in order, and never the message being written.
 */
export function openForTyping<T>(open: () => T): T {
  return flushSync(open)
}
