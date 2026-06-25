import type { SectionLabel } from "@wav-analyzer/shared";

/** Section label → accent color. drop=hot, breakdown=cool, build=amber, etc. */
export const SECTION_COLORS: Record<SectionLabel, string> = {
  drop: "#ff5d6c",
  groove: "#e0567a",
  build: "#ffb23e",
  breakdown: "#3f7bff",
  intro: "#6b7488",
  outro: "#6b7488",
  verse: "#7c5cff",
  chorus: "#34d99b",
  bridge: "#b07cff",
  section: "#5b6580",
};

export function sectionColor(label: SectionLabel): string {
  return SECTION_COLORS[label] ?? SECTION_COLORS.section;
}

/**
 * Compose the human display label for a section. The analyzer keeps the section
 * `label` as a plain "groove" but, when a track has multiple grooves that
 * self-similarity can tell apart, tags an A/B `grooveVariant`. We render those
 * as "groove A" / "groove B" (capitalization is handled by CSS) and fall back
 * to the plain label whenever there's no variant (non-groove, too few grooves,
 * or a low-confidence distinction). The base label is preserved verbatim so the
 * section color mapping (which keys off `label`) keeps working.
 */
export function sectionDisplayLabel(
  label: string,
  grooveVariant?: "A" | "B" | null,
): string {
  if (
    label.toLowerCase() === "groove" &&
    (grooveVariant === "A" || grooveVariant === "B")
  ) {
    return `${label} ${grooveVariant}`;
  }
  return label;
}

export function hexToRgba(hex: string, alpha: number): string {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
