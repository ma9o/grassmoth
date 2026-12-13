import { ResponseChart } from "@/components/charts/spec-chart";
import { FUNCTION_CHART_HEIGHT } from "@/lib/dag/indicator-layout";
import { COMPARISON_COLORS, DAG_COLORS } from "@/lib/dag/palette";
import type { FocusedParts, GraphFocus } from "@/lib/dag/selection";
import type { FunctionBox, SpecLink } from "@/lib/dag/spec-layout";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { glyphKey } from "@/lib/model-asset/spec-plots";
import { DagEdge } from "../core/dag-edge";
import { WarningMark } from "./layered-graph-marks";
import { glyphControls, type SpecView } from "./layered-spec-glyphs";

function functionNodeLit(box: FunctionBox, focused: FocusedParts): boolean {
  if (box.mechanism) return focused.mechanisms.has(box.mechanism);
  if (box.glyph.selection.kind === "indicator") {
    return focused.indicators.has(box.glyph.selection.id);
  }
  return focused.constructs.has(box.glyph.construct);
}

export function FunctionNode({
  box,
  spec,
  focused,
  onFocus,
  failures,
}: {
  readonly box: FunctionBox;
  readonly spec: SpecView;
  readonly focused: FocusedParts | null;
  readonly onFocus: (focus: GraphFocus | null) => void;
  readonly failures: readonly string[];
}) {
  const { glyph, mechanism } = box;
  const controls = glyphControls(spec, glyph);
  const selected = controls["aria-pressed"];
  const several = glyph.slices.length > 1;
  const dimmed = focused !== null && !functionNodeLit(box, focused);
  const focus: GraphFocus = mechanism ? { kind: "mechanism", id: mechanism } : glyph.selection;
  const hover = (active: boolean) => onFocus(active ? focus : null);
  return (
    <g
      {...controls}
      onPointerEnter={() => hover(true)}
      onPointerLeave={() => hover(false)}
      onFocus={() => hover(true)}
      onBlur={() => hover(false)}
      data-mechanism-id={mechanism ?? undefined}
      data-function-id={box.id}
      data-indicator-arrow={mechanism ? undefined : glyph.selection.id}
      transform={`translate(${box.x},${box.y})`}
      opacity={dimmed && !selected ? 0.25 : 1}
      aria-label={mechanism ? `Mechanism ${glyph.label}` : `Expected reading for ${glyph.label}`}
    >
      <title>{`${glyph.label} · ${glyph.units}`}</title>
      <rect
        width={box.width}
        height={box.height}
        rx={5}
        fill={DAG_COLORS.col}
        stroke={selected ? "var(--primary)" : DAG_COLORS.line}
        strokeWidth={selected ? 1.8 : 1}
      />
      {box.name.map((line, i) => (
        <text
          // eslint-disable-next-line react/no-array-index-key -- A position identifies a line in this wrapped name.
          key={i}
          x={8}
          y={15 + 14 * i}
          fontSize={11}
          fontWeight={600}
          fill={DAG_COLORS.slate}
        >
          {line}
        </text>
      ))}
      {glyph.slices.map((slice, i) => {
        const top = box.name.length * 14 + 6 + i * (FUNCTION_CHART_HEIGHT + (several ? 14 : 0));
        return (
          <g key={slice.input ?? "constant"} transform={`translate(7,${top})`}>
            {several && (
              <text y={10} fontSize={10} fill={DAG_COLORS.slate}>
                {slice.plot.kind === "plot" ? slice.plot.value.axis?.label : slice.input}
              </text>
            )}
            <foreignObject
              y={several ? 14 : 0}
              width={box.width - 14}
              height={FUNCTION_CHART_HEIGHT}
              pointerEvents="none"
            >
              <ResponseChart
                slice={slice}
                width={box.width - 14}
                height={FUNCTION_CHART_HEIGHT}
                reading={mechanism === null}
              />
            </foreignObject>
          </g>
        );
      })}
      <WarningMark x={box.width - 15} y={3} failures={failures} />
    </g>
  );
}

function linkLit(link: SpecLink, focused: FocusedParts): boolean {
  if (link.mechanism) return focused.mechanisms.has(link.mechanism);
  if (link.selection.kind === "edge") return focused.edges.has(link.selection.id);
  if (link.selection.kind === "indicator") return focused.indicators.has(link.selection.id);
  return link.carry && focused.constructs.has(link.selection.id);
}

function linkStyle(
  active: boolean,
  change: keyof typeof COMPARISON_COLORS | undefined,
  dimmed: boolean,
  zoom: number,
) {
  if (active) return { color: "var(--primary)", width: 1.5, opacity: 0.95 };
  if (change === undefined) {
    return { color: DAG_COLORS.slate, width: 1.5, opacity: dimmed ? 0.22 : 0.95 };
  }
  return { color: COMPARISON_COLORS[change], width: Math.max(1.5, 3 / zoom), opacity: 1 };
}

export function SpecConnection({
  link,
  labels,
  focused,
  selection,
  change,
  zoom = 1,
}: {
  readonly link: SpecLink;
  readonly labels: ReadonlyMap<string, string>;
  readonly focused: FocusedParts | null;
  readonly selection: EntitySelection | null;
  readonly change?: keyof typeof COMPARISON_COLORS | undefined;
  readonly zoom?: number;
}) {
  const key = glyphKey(link.selection);
  const active =
    selection !== null &&
    (glyphKey(selection) === key ||
      (link.mechanism !== null &&
        selection.kind !== "indicator" &&
        selection.glyph === link.mechanism));
  const lit = active || (focused !== null && linkLit(link, focused));
  const style = linkStyle(active, change, focused !== null && !lit, zoom);
  const label = `${labels.get(link.source)} → ${labels.get(link.target)}${link.carry ? " (next time slice)" : ""}`;
  return (
    <g
      data-source={link.source}
      data-target={link.target}
      data-edge-id={link.selection.kind === "edge" ? link.selection.id : undefined}
      data-change={change}
      data-carry-id={link.carry ? link.source : undefined}
      aria-label={label}
      role="img"
    >
      <title>{label}</title>
      <DagEdge
        points={link.points}
        color={style.color}
        dashed={link.carry}
        width={style.width}
        highlighted={active}
        opacity={style.opacity}
      />
    </g>
  );
}
