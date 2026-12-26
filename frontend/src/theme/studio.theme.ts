// The studio's theme: Astryx "neutral" with the Model3D orange as its accent.
// Change colours, type and component styling here, then run `npm run theme`.

import { defineTheme } from '@astryxdesign/core/theme'
import { neutralTheme } from '@astryxdesign/theme-neutral'

const orange = '#ff9d45'

export const colorModes = ['dark'] as const

export const studioTheme = defineTheme({
  name: 'studio',
  extends: neutralTheme,
  tokens: {
    '--color-accent': orange,
    '--color-accent-muted': '#ff9d4524',
    '--color-text-accent': orange,
    '--color-icon-accent': orange,
    '--color-on-accent': '#121316',
  },
})
