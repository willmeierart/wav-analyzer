import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ReactNode,
  type TransitionEvent as ReactTransitionEvent,
} from "react";
import { ChevronIcon } from "./icons";

/**
 * Progressive-disclosure primitive shared by every dense module on the detail
 * page (report cards, deep sub-sections, comparison sections).
 *
 * A {@link Collapsible} shows a always-visible header — title + a concise,
 * data-derived OVERVIEW line that captures the takeaway — and toggles a smooth
 * region holding the full detail. It is accessible (real <button> header with
 * `aria-expanded`/`aria-controls`, native keyboard toggle) and masonry-safe
 * (collapsed cards are short so the multi-column report grid packs tightly).
 *
 * Heavy children are MOUNTED ONLY WHILE OPEN (kept through the close animation,
 * then unmounted) so the time-aligned playhead cursors/charts inside a section
 * only do work when that section is actually visible.
 */

/* ----------------------------------------------------------- group control */

interface CollapsibleGroupValue {
  /** Register a card's open-setter so "expand/collapse all" can drive it. */
  register: (setOpen: (open: boolean) => void) => () => void;
  /** Open or close every registered card at once. */
  setAll: (open: boolean) => void;
}

const CollapsibleGroupContext = createContext<CollapsibleGroupValue | null>(null);

/**
 * Wrap a set of {@link Collapsible}s so an "expand all / collapse all" control
 * (via {@link useCollapsibleGroup}) can toggle them together. Each card still
 * owns its individual open state + persistence; the group only broadcasts.
 */
export function CollapsibleGroup({ children }: { children: ReactNode }) {
  const setters = useRef<Set<(open: boolean) => void>>(new Set());

  const register = useCallback((setOpen: (open: boolean) => void) => {
    setters.current.add(setOpen);
    return () => {
      setters.current.delete(setOpen);
    };
  }, []);

  const setAll = useCallback((open: boolean) => {
    for (const fn of setters.current) fn(open);
  }, []);

  const value = useMemo<CollapsibleGroupValue>(() => ({ register, setAll }), [register, setAll]);

  return (
    <CollapsibleGroupContext.Provider value={value}>{children}</CollapsibleGroupContext.Provider>
  );
}

/** Access the enclosing {@link CollapsibleGroup}'s expand/collapse-all control. */
export function useCollapsibleGroup(): CollapsibleGroupValue | null {
  return useContext(CollapsibleGroupContext);
}

/* -------------------------------------------------------------- component */

type CollapsibleVariant = "card" | "panel";

interface CollapsibleProps {
  /** Header title — always visible. */
  title: ReactNode;
  /** Concise, data-derived takeaway shown in the header (esp. when collapsed). */
  overview?: ReactNode;
  /**
   * Compact, STATIC mini-graphic shown only while collapsed — an informative
   * visual preview of the section (sparkline, mini-timeline, meter, …) derived
   * from data the card already has. Must be cheap: no per-frame work and no
   * playhead cursor (the full interactive charts mount only when expanded).
   */
  preview?: ReactNode;
  icon?: ReactNode;
  kicker?: ReactNode;
  /** Small trailing meta (e.g. version/model chips) shown before the chevron. */
  meta?: ReactNode;
  /**
   * Accepted for call-site compatibility but no longer authoritative: every
   * section now INITIALIZES FULLY EXPANDED on load (collapsing is session-only).
   */
  defaultOpen?: boolean;
  /**
   * Accepted for call-site compatibility but intentionally unused: open/closed
   * state is no longer persisted to localStorage. Restoring a stale set on load
   * surprised users ("things expanded that I didn't expand"), so the default is
   * simply "everything open" each visit.
   */
  storageKey?: string;
  /** "card" = full elevated panel (masonry item); "panel" = lighter nested block. */
  variant?: CollapsibleVariant;
  className?: string;
  bodyClassName?: string;
  children: ReactNode;
}

export function Collapsible({
  title,
  overview,
  preview,
  icon,
  kicker,
  meta,
  variant = "card",
  className = "",
  bodyClassName,
  children,
}: CollapsibleProps) {
  // Every section starts FULLY EXPANDED on load — no localStorage restore, so a
  // refresh can never surprise the user with a stale collapsed/expanded set.
  // Collapsing is session-only (state below), so sections stay closable +
  // re-openable but always reset to open on the next load.
  const [open, setOpenState] = useState(true);
  // Children stay mounted while open AND through the closing animation, then are
  // unmounted once collapsed so the inner playhead cursors / charts idle when
  // the section isn't visible. `expanded` drives the visual (grid-rows) state,
  // flipped one frame AFTER `rendered` so the open animation has a 0fr start.
  const [rendered, setRendered] = useState(true);
  const [expanded, setExpanded] = useState(true);
  const regionRef = useRef<HTMLDivElement>(null);
  const regionId = useId();

  const setOpen = useCallback((next: boolean) => setOpenState(next), []);

  // Drive the mount + animation state machine off `open`.
  useEffect(() => {
    if (open) {
      // Mount content first (at 0fr), then flip to 1fr only after the browser has
      // painted that collapsed frame (double rAF) so grid-template-rows actually
      // animates open rather than snapping.
      setRendered(true);
      let raf2 = 0;
      const raf1 = requestAnimationFrame(() => {
        raf2 = requestAnimationFrame(() => setExpanded(true));
      });
      return () => {
        cancelAnimationFrame(raf1);
        cancelAnimationFrame(raf2);
      };
    }
    // Closing: animate 1fr → 0fr now; unmount after the transition (transitionend
    // below, with a duration-matched fallback for reduced-motion / no transition).
    setExpanded(false);
    const t = window.setTimeout(() => setRendered(false), 320);
    return () => window.clearTimeout(t);
  }, [open]);

  // Group "expand all / collapse all" broadcasts through the same persisted path.
  const group = useCollapsibleGroup();
  useEffect(() => {
    if (!group) return;
    return group.register(setOpen);
  }, [group, setOpen]);

  const onToggle = useCallback(() => setOpen(!open), [open, setOpen]);

  const onTransitionEnd = useCallback(
    (e: ReactTransitionEvent<HTMLDivElement>) => {
      if (e.target === regionRef.current && e.propertyName === "grid-template-rows" && !open) {
        setRendered(false);
      }
    },
    [open],
  );

  const rootClass =
    variant === "card"
      ? `card collapsible collapsible-card ${expanded ? "is-open" : ""} ${className}`
      : `collapsible collapsible-panel ${expanded ? "is-open" : ""} ${className}`;
  const bodyClass = bodyClassName ?? (variant === "card" ? "card-body" : "collapsible-panel-body");

  return (
    <section className={rootClass.trim()}>
      <button
        type="button"
        className="collapsible-head"
        aria-expanded={open}
        aria-controls={regionId}
        onClick={onToggle}
      >
        <span className="collapsible-head-row">
          <span className="collapsible-head-main">
            <span className="collapsible-title">
              {icon && <span className="ic">{icon}</span>}
              <span className="collapsible-title-text">{title}</span>
              {kicker && <span className="card-kicker">{kicker}</span>}
            </span>
            {overview && (
              <span
                className="collapsible-overview"
                title={typeof overview === "string" ? overview : undefined}
              >
                {overview}
              </span>
            )}
          </span>
          {meta && <span className="collapsible-meta">{meta}</span>}
          <span className="collapsible-chevron" aria-hidden>
            <ChevronIcon size={18} />
          </span>
        </span>
        {/* Static collapsed preview — hidden via CSS once the full body opens. */}
        {preview && (
          <span className="collapsible-preview" aria-hidden>
            {preview}
          </span>
        )}
      </button>

      <div
        id={regionId}
        ref={regionRef}
        className="collapsible-region"
        role="region"
        onTransitionEnd={onTransitionEnd}
      >
        {/* The grid-sized clip wrapper carries NO padding so a closed `0fr` track
            collapses fully to zero height; the padded body lives one level in. */}
        <div className="collapsible-inner">
          <div className={bodyClass}>{rendered && children}</div>
        </div>
      </div>
    </section>
  );
}

/* --------------------------------------------------- expand/collapse all UI */

/**
 * Toolbar button pair that toggles every {@link Collapsible} in the enclosing
 * {@link CollapsibleGroup}. Renders nothing when there is no group in scope.
 */
export function ExpandCollapseAll({ className = "" }: { className?: string }) {
  const group = useCollapsibleGroup();
  if (!group) return null;
  return (
    <div className={`collapse-all ${className}`.trim()}>
      <button type="button" className="btn ghost sm" onClick={() => group.setAll(true)}>
        Expand all
      </button>
      <button type="button" className="btn ghost sm" onClick={() => group.setAll(false)}>
        Collapse all
      </button>
    </div>
  );
}
