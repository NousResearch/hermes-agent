import { createContext } from 'react'

import type { DesktopTheme } from './types'

// Keep the glyph dependency independent of the full theme provider and palette changes.
export const PixelIconContext = createContext<DesktopTheme['pixelIcons']>(undefined)
