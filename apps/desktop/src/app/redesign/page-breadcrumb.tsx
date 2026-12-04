import './portal-page-header.css'

import type { ReactNode } from 'react'

/** One step of a page's trail: the parents are links, the last step is the page itself. */
export interface PageBreadcrumbItem {
  label: ReactNode
  /** Present on parent steps (a list or section the page was reached from), absent on the last. */
  onClick?: () => void
}

interface PageBreadcrumbProps {
  /** Names the trail for assistive tech (the page family it belongs to). */
  label: string
  items: readonly PageBreadcrumbItem[]
}

/**
 * The one page breadcrumb (HADESK-387, Foundations 03): detail pages reached from a list only.
 * 60% ink at 12/16, its parent steps 90% ink and underlined under the pointer, the current page
 * plain text; `›` separates the steps. It sits inside the page top band, 8px above the H1, so the
 * H1 lands at the same y whether a page has a trail or not.
 */
export function PageBreadcrumb({ items, label }: PageBreadcrumbProps) {
  return (
    <nav aria-label={label} className="portal-page-breadcrumb">
      {items.map((item, index) => {
        const last = index === items.length - 1

        return (
          <span className="portal-page-breadcrumb-step" key={index}>
            {index > 0 && (
              <span aria-hidden className="portal-page-breadcrumb-sep">
                ›
              </span>
            )}
            {last || !item.onClick ? (
              <span aria-current={last ? 'page' : undefined} className="portal-page-breadcrumb-current">
                {item.label}
              </span>
            ) : (
              <button className="portal-page-breadcrumb-link" onClick={item.onClick} type="button">
                {item.label}
              </button>
            )}
          </span>
        )
      })}
    </nav>
  )
}
