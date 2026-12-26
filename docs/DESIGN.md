# Design system

The interface uses [Astryx](https://github.com/meta/astryx) (MIT, React 19, currently beta)
with one theme: Astryx "neutral" plus the studio's orange accent, dark mode only.

## Rules that keep it consistent

- Every control and every piece of text comes from `@astryxdesign/core`. Do not hand-style a
  `<button>` or `<input>`.
- Colours, type, radius and component styling change in `frontend/src/theme/studio.theme.ts`,
  never in a component. Then run `npm run theme` and commit the generated `studio.*` files.
- Tailwind is for layout only (flex, grid, spacing, size). Its colour names map to theme
  tokens: `bg-body`, `bg-surface`, `bg-popover`, `border-border`, `text-accent`. Note that
  `muted` is a background colour here; secondary text is `<Text color="secondary">`.
- One button per job: `primary` for Generate, default for actions, `ghost` inside the
  viewer toolbar. `sm` in the side panels, default size over the viewer.

To look up a component: `npx @astryxdesign/cli@0.7.36 component <Name>` in `frontend/`.

## Upgrading

Astryx is in beta, so the three packages are pinned to exact versions. Upgrade
`@astryxdesign/core` and `@astryxdesign/theme-neutral` together, change the CLI version in
the `theme` script to match, run `npm run theme`, then look at every screen.
