"use client";

import { Button } from "../button/button";
import { useLayoutEffect, useRef, useState } from "react";
import { ArrowLeft01Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "../lib/icons";
import { animate, motion, useMotionValue, useReducedMotion } from "motion/react";
import { motionTokensV2 as motionTokens } from "../lib/motion-tokens";
import styles from "./pagination.module.css";
export interface PaginationProps { page: number; pageCount: number; onPageChange: (page: number) => void; label?: string }
export function Pagination({ page, pageCount, onPageChange, label = "Pagination" }: PaginationProps) {
  const reduced = useReducedMotion() ?? false;
  const navRef = useRef<HTMLElement>(null);
  const markX = useMotionValue(0);
  const markY = useMotionValue(0);
  const safePageCount = Math.max(0, Math.floor(pageCount));
  const currentPage = safePageCount > 0 ? Math.min(Math.max(1, Math.floor(page)), safePageCount) : 0;
  // Keep the arrows and the current page together on narrow screens.
  const [compact, setCompact] = useState(false);
  useLayoutEffect(() => {
    const parent = navRef.current?.parentElement;
    if (!parent) return;
    const measure = () => setCompact(parent.clientWidth < 332 && window.matchMedia("(pointer: coarse), (max-width: 640px)").matches);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(parent);
    return () => observer.disconnect();
  }, [safePageCount]);
  const windowSize = compact ? 3 : 5;
  const start = Math.max(1, Math.min(safePageCount - windowSize + 1, currentPage - Math.floor(windowSize / 2)));
  const visible = Array.from({ length: Math.min(safePageCount, windowSize) }, (_, index) => start + index);

  // One mark travels to the current page's final slot. Until it has measured once (and during server render),
  // the current button draws its own border so nothing flashes before hydration.
  useLayoutEffect(() => {
    const nav = navRef.current;
    const current = nav?.querySelector<HTMLElement>("[aria-current='page']");
    if (!nav || !current) return;
    const place = (instant: boolean) => {
      const x = current.offsetLeft, y = current.offsetTop;
      if (instant || reduced || current.matches(":focus-visible")) { markX.jump(x); markY.jump(y); return; }
      animate(markX, x, motionTokens.spring.morph);
      animate(markY, y, motionTokens.spring.morph);
    };
    place(!("markReady" in nav.dataset));
    nav.dataset.markReady = "";
    let size = `${nav.offsetWidth}x${nav.offsetHeight}`;
    const observer = new ResizeObserver(() => { const next = `${nav.offsetWidth}x${nav.offsetHeight}`; if (next !== size) { size = next; place(true); } });
    observer.observe(nav);
    return () => observer.disconnect();
  }, [currentPage, start, compact, safePageCount, reduced, markX, markY]);

  if (!safePageCount) return <nav className={styles.nav} aria-label={label} />;
  return <nav ref={navRef} className={styles.nav} aria-label={label}><Button variant="ghost" size="sm" type="button" className={styles.step} onClick={() => onPageChange(currentPage - 1)} disabled={currentPage <= 1} aria-label="Previous page"><Icon icon={ArrowLeft01Icon} /></Button>
    <motion.span aria-hidden="true" className={styles.mark} style={{ x: markX, y: markY }} />
    {visible.map(number => <Button variant="ghost" size="sm" type="button" key={number}
      onClick={() => onPageChange(number)} aria-label={"Page " + number} aria-current={currentPage === number ? "page" : undefined}>{number}</Button>)}
    <Button variant="ghost" size="sm" type="button" className={styles.step} onClick={() => onPageChange(currentPage + 1)} disabled={currentPage >= safePageCount} aria-label="Next page"><Icon icon={ArrowRight01Icon} /></Button></nav>;
}
