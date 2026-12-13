/**
 * Color language for the bespoke DAG renderer, matching the analysis "Living DAG"
 * design playground exactly. The one axis nodes & edges read on is pos/neg:
 * teal = above set-point / positive push, red = below / negative, calm neutral
 * near zero. Hex values are the playground's, kept literal for pixel fidelity.
 */
export const DAG_COLORS = {
  /** Positive / above set-point (teal). */
  positive: "#0d9488",
  /** Negative / below set-point (red). */
  negative: "#e11d48",
  /** Near-zero sign / neutral edge. */
  neutral: "#cbd5e1",
  /** Reference series, muted text, realized dots. */
  muted: "#64748b",
  /** A latent's single baseline line when no intervention has moved it. */
  slate: "#475569",
  /** do() intervention accent (blue). */
  intervention: "#2563eb",
  /** Counterfactual 95% CrI fill. */
  tealSoft: "rgba(13,148,136,.15)",
  /** Baseline 95% CrI fill. */
  mutedSoft: "rgba(100,116,139,.22)",
  /** do() vertical-marker soft fill. */
  blueSoft: "rgba(37,99,235,.11)",
  /** Primary ink. */
  ink: "#161d29",
  /** Hairlines / borders. */
  line: "#d7dde6",
  line2: "#b9c3d1",
  /** Subtle tinted surface for chips, operator tiles, and bands. */
  col: "#f5f7fa",
  /** Pruned (severed) edge. */
  pruned: "#c2cbd7",
  /** Severed-edge scissors glyph. */
  scissors: "#8c9ab0",
  /** Realized factual dots. */
  realized: "#64748b",
} as const;

export const COMPARISON_COLORS = { added: "#059669", removed: "#e11d48", revised: "#d97706" };
export const BLOCKING = "#dc2626";
export const LATENT = "#d97706";
