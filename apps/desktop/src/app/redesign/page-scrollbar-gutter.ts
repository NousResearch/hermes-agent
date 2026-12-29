/** The width `scrollbar-gutter: stable` really reserves beside a page scroller, on `<html>` as
 *  `--portal-page-scrollbar-gutter` (tokens/space.css).
 *
 *  A page stage that scrolls reserves its scrollbar on both sides and gives that width back, so its
 *  column matches the pages that keep their scrollbar out of the column some other way
 *  (portal-pages.css). What it reserves depends on the browser, not the stylesheet: Chromium draws
 *  the styled 14px page scrollbar, while overlay scrollbars (macOS "show scroll bars when
 *  scrolling" in a browser that ignores `::-webkit-scrollbar`) reserve nothing, and giving the
 *  stylesheet's 14px back there widened Library and the agent pages by that much on each side.
 *
 *  So the gutter is measured, on a hidden probe that stays mounted: a page zone (where the page
 *  scrollbar styles apply) holding a `scrollbar-gutter: stable` scroller. Its content box narrows by
 *  exactly the gutter, so a ResizeObserver re-reads it whenever that changes — the redesign's
 *  stylesheets arriving after boot, browser zoom rescaling a native scrollbar, the OS switching
 *  scrollbar styles. */
export const PAGE_SCROLLBAR_GUTTER_PROPERTY = '--portal-page-scrollbar-gutter'

export function installPageScrollbarGutter(): void {
  const probe = document.createElement('div')
  probe.setAttribute('aria-hidden', 'true')
  probe.setAttribute('data-zone-page', '')
  probe.setAttribute('data-slot', 'page-scrollbar-probe')
  probe.style.cssText =
    'position:fixed;top:0;left:0;width:6rem;height:1rem;visibility:hidden;pointer-events:none;contain:strict'

  const scroller = document.createElement('div')
  scroller.style.cssText = 'width:100%;height:100%;overflow-y:auto;scrollbar-gutter:stable'
  probe.append(scroller)
  document.body.append(probe)

  const sync = () => {
    const gutter = Math.max(0, scroller.offsetWidth - scroller.clientWidth)
    document.documentElement.style.setProperty(PAGE_SCROLLBAR_GUTTER_PROPERTY, `${gutter}px`)
  }

  sync()
  new ResizeObserver(sync).observe(scroller)
}
