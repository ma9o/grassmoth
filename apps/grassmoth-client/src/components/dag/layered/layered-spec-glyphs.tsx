import type { ConstructId } from "@grassmoth/api-types";
import { SpecLawChart } from "@/components/charts/spec-chart";
import { DAG_COLORS } from "@/lib/dag/palette";
import type { EntitySelection } from "@/lib/model-asset/selection";
import {
  glyphKey,
  type SpecGlyph,
  type SpecPlots,
  stateLawGlyphs,
} from "@/lib/model-asset/spec-plots";
import type { SpecLawPlot } from "@/lib/model-asset/spec-state-law";
import { formatScaleValue } from "@/lib/model-asset/value-scale";
import type { Box } from "./layered-card-strip";
import { graphButton } from "./layered-graph-marks";

export interface SpecView {
  readonly plots: SpecPlots;
  readonly selected: string | null;
  readonly select: (node: EntitySelection) => void;
}

interface ReadoutBadge {
  readonly key: string;
  readonly text: string;
  readonly muted: boolean;
  readonly width: number;
}

const PILL_HEIGHT = 22;
const PILL_GAP = 7;

function fixedPointValue(law: SpecLawPlot): number | null {
  if (law.shape.kind !== "plot") return null;
  const { curve, atoms, referenceAtom } = law.shape.value;
  if (curve.length > 0 || atoms === null || atoms[0] !== atoms[1]) return null;
  return referenceAtom ?? atoms[0];
}

function badgeWidth(text: string): number {
  return Math.round(text.length * 5.4 + 18);
}

function deterministicBadges(
  laws: readonly Extract<SpecGlyph, { readonly kind: "distribution" }>[],
): readonly ReadoutBadge[] | null {
  const fixed = laws.flatMap((glyph) => {
    const value = fixedPointValue(glyph.law);
    return value === null ? [] : [{ glyph, value }];
  });
  if (fixed.length !== laws.length) return null;
  const initial = fixed[0];
  if (!initial) return null;
  const initialText = `Initial ${formatScaleValue(initial.value, initial.glyph.law.scale)}`;
  const badges: ReadoutBadge[] = [
    { key: "initial", text: initialText, muted: false, width: badgeWidth(initialText) },
  ];
  const noise = fixed[1];
  if (noise !== undefined) {
    const noiseText =
      noise.value === 0
        ? "Deterministic · no noise"
        : `${noise.glyph.label} ${formatScaleValue(noise.value, noise.glyph.law.scale)}`;
    badges.push({ key: "noise", text: noiseText, muted: true, width: badgeWidth(noiseText) });
  }
  return badges;
}

function layoutBadges(badges: readonly ReadoutBadge[], box: Box) {
  const rowWidth =
    badges.reduce((sum, badge) => sum + badge.width, 0) + Math.max(0, badges.length - 1) * PILL_GAP;
  const sideBySide = rowWidth <= box.width;
  const stackHeight = badges.length * PILL_HEIGHT + Math.max(0, badges.length - 1) * 6;
  const startY = sideBySide ? (box.height - PILL_HEIGHT) / 2 : (box.height - stackHeight) / 2;
  const rowStart = (box.width - rowWidth) / 2;
  return badges.map((badge, i) => {
    const offset = badges.slice(0, i).reduce((sum, prev) => sum + prev.width + PILL_GAP, rowStart);
    return {
      ...badge,
      x: sideBySide ? offset : (box.width - badge.width) / 2,
      y: sideBySide ? startY : startY + i * (PILL_HEIGHT + 6),
    };
  });
}

function DeterministicReadout({
  badges,
  description,
  box,
}: {
  readonly badges: readonly ReadoutBadge[];
  readonly description: string;
  readonly box: Box;
}) {
  const placed = layoutBadges(badges, box);
  return (
    <g transform={`translate(${box.x},${box.top})`} role="img" aria-label={description}>
      <title>{description}</title>
      {placed.map((badge) => (
        <g key={badge.key} transform={`translate(${badge.x},${badge.y})`}>
          <rect
            width={badge.width}
            height={PILL_HEIGHT}
            rx={PILL_HEIGHT / 2}
            fill={DAG_COLORS.col}
            stroke={DAG_COLORS.line}
            strokeWidth={1}
          />
          <text
            x={badge.width / 2}
            y={14.5}
            textAnchor="middle"
            fontSize={9.5}
            fontWeight={badge.muted ? 500 : 600}
            fill={badge.muted ? DAG_COLORS.slate : DAG_COLORS.ink}
          >
            {badge.text}
          </text>
        </g>
      ))}
    </g>
  );
}

export function StateLawStrip({
  spec,
  id,
  box,
}: {
  readonly spec: SpecView;
  readonly id: ConstructId;
  readonly box: Box;
}) {
  const laws = stateLawGlyphs(spec.plots, id);
  if (laws.length === 0) return null;
  const badges = deterministicBadges(laws);
  if (badges !== null) {
    const description = laws.map((glyph) => `${glyph.label} · ${glyph.law.family}`).join("; ");
    return <DeterministicReadout badges={badges} description={description} box={box} />;
  }
  const width = box.width / laws.length;
  return (
    <g transform={`translate(${box.x},${box.top})`}>
      {laws.map((glyph, i) => (
        <g
          key={glyph.label}
          transform={`translate(${i * width},0)`}
          role="img"
          aria-label={`${glyph.label} · ${glyph.law.family}`}
        >
          <foreignObject x={2} y={0} width={width - 4} height={box.height} pointerEvents="none">
            <SpecLawChart
              law={glyph.law}
              width={width - 4}
              height={box.height}
              captions
              showLabel
              retained={glyph.law.retained}
            />
          </foreignObject>
        </g>
      ))}
    </g>
  );
}

export function glyphControls(spec: SpecView, glyph: SpecGlyph) {
  const key = glyphKey(glyph.selection);
  const selected = spec.selected === key;
  return {
    ...graphButton(() => spec.select(glyph.selection)),
    "data-glyph": key,
    "aria-pressed": selected,
  };
}
