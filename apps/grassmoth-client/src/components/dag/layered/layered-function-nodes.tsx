import { ResponseChart } from "@/components/charts/spec-chart";
import { FUNCTION_CHART_HEIGHT } from "@/lib/dag/indicator-layout";
import { COMPARISON_COLORS, DAG_COLORS } from "@/lib/dag/palette";
import type { FocusedParts, GraphFocus } from "@/lib/dag/selection";
import type { FunctionBox, SpecLink } from "@/lib/dag/spec-layout";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { glyphKey } from "@/lib/model-asset/spec-plots";
import { DagEdge } from "../core/dag-edge";
import { graphButton, WarningMark } from "./layered-graph-marks";
import { glyphControls, type SpecView } from "./layered-spec-glyphs";

function functionNodeLit(box: FunctionBox, focused: FocusedParts): boolean {
  if (box.mechanism) return focused.mechanisms.has(box.mechanism);
  if (box.glyph.selection.kind === "indicator") {
    return focused.indicators.has(box.glyph.selection.id);
  }
  return focused.constructs.has(box.glyph.construct);
}

function functionNodeOpacity(
  focused: FocusedParts | null,
  lit: boolean,
  receded: boolean,
  selected: boolean,
): number {
  if (selected) return 1;
  if (focused !== null) return lit ? 1 : 0.28;
  return receded ? 0.52 : 1;
}

export function FunctionNode({
  box,
  spec,
  focused,
  onFocus,
  failures,
  receded = false,
}: {
  readonly box: FunctionBox;
  readonly spec: SpecView;
  readonly focused: FocusedParts | null;
  readonly onFocus: (focus: GraphFocus | null) => void;
  readonly failures: readonly string[];
  readonly receded?: boolean;
}) {
  const { glyph, mechanism } = box;
  const controls = glyphControls(spec, glyph);
  const selected = controls["aria-pressed"];
  const several = glyph.slices.length > 1;
  const lit = focused !== null && functionNodeLit(box, focused);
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
      opacity={functionNodeOpacity(focused, lit, receded, selected)}
      aria-label={mechanism ? `Mechanism ${glyph.label}` : `Expected reading for ${glyph.label}`}
    >
      <title>{`${glyph.label} · ${glyph.units}`}</title>
      <rect
        width={box.width}
        height={box.height}
        rx={6}
        fill={DAG_COLORS.col}
        stroke={selected ? "var(--primary)" : DAG_COLORS.line2}
        strokeWidth={selected ? 1.9 : 1}
        strokeDasharray={mechanism === null && !selected ? "3 2.5" : undefined}
      />
      {mechanism !== null && (
        <rect
          x={0.5}
          y={4}
          width={2.5}
          height={box.height - 8}
          rx={1.25}
          fill={selected ? "var(--primary)" : DAG_COLORS.slate}
          fillOpacity={selected ? 0.9 : 0.45}
        />
      )}
      {box.name.map((line, i) => (
        <text
          // eslint-disable-next-line react/no-array-index-key -- A position identifies a line in this wrapped name.
          key={i}
          x={mechanism === null ? 8 : 10}
          y={15 + 14 * i}
          fontSize={11.5}
          fontWeight={600}
          fill={mechanism === null ? DAG_COLORS.slate : DAG_COLORS.ink}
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
                outputScale={glyph.outputScale}
                reading={mechanism === null}
                retained={glyph.retained}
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

function linkOpacity(focused: boolean, lit: boolean, receded: boolean): number {
  if (focused) return lit ? 0.95 : 0.25;
  return receded ? 0.42 : 0.92;
}

function linkStyle({
  active,
  change,
  focused,
  lit,
  receded,
  zoom,
}: {
  readonly active: boolean;
  readonly change: keyof typeof COMPARISON_COLORS | undefined;
  readonly focused: boolean;
  readonly lit: boolean;
  readonly receded: boolean;
  readonly zoom: number;
}) {
  if (active) return { color: "var(--primary)", width: 1.75, opacity: 0.95 };
  if (change !== undefined) {
    return {
      color: COMPARISON_COLORS[change],
      width: Math.min(2.8, Math.max(1.8, 1.5 / zoom)),
      opacity: 1,
    };
  }
  return {
    color: DAG_COLORS.slate,
    width: 1.45,
    opacity: linkOpacity(focused, lit, receded),
  };
}

function isLinkActive(link: SpecLink, selection: EntitySelection | null): boolean {
  if (selection === null) return false;
  if (glyphKey(selection) === glyphKey(link.selection)) return true;
  return (
    link.mechanism !== null && selection.kind !== "indicator" && selection.glyph === link.mechanism
  );
}

function bareEdgeProps({
  link,
  active,
  onSelect,
  onFocus,
}: {
  readonly link: SpecLink;
  readonly active: boolean;
  readonly onSelect: ((selection: EntitySelection) => void) | undefined;
  readonly onFocus: ((focus: GraphFocus | null) => void) | undefined;
}) {
  if (link.mechanism !== null || link.selection.kind !== "edge" || !onSelect) {
    return {
      group: { role: "img" as const },
      edge: { interactive: false },
    };
  }
  const select = () => onSelect(link.selection);
  return {
    group: {
      ...graphButton(select),
      "aria-pressed": active,
      ...(onFocus
        ? {
            onFocus: () => onFocus(link.selection),
            onBlur: () => onFocus(null),
          }
        : {}),
    },
    edge: {
      interactive: true,
      ...(onFocus
        ? { onHoverChange: (hovered: boolean) => onFocus(hovered ? link.selection : null) }
        : {}),
    },
  };
}

export function SpecConnection({
  link,
  labels,
  focused,
  selection,
  change,
  zoom = 1,
  receded = false,
  onSelect,
  onFocus,
}: {
  readonly link: SpecLink;
  readonly labels: ReadonlyMap<string, string>;
  readonly focused: FocusedParts | null;
  readonly selection: EntitySelection | null;
  readonly change?: keyof typeof COMPARISON_COLORS | undefined;
  readonly zoom?: number;
  readonly receded?: boolean;
  readonly onSelect?: ((selection: EntitySelection) => void) | undefined;
  readonly onFocus?: ((focus: GraphFocus | null) => void) | undefined;
}) {
  const active = isLinkActive(link, selection);
  const lit = active || (focused !== null && linkLit(link, focused));
  const style = linkStyle({
    active,
    change,
    focused: focused !== null,
    lit,
    receded,
    zoom,
  });
  const label = `${labels.get(link.source)} → ${labels.get(link.target)}${link.carry ? " (next time slice)" : ""}`;
  const interaction = bareEdgeProps({ link, active, onSelect, onFocus });
  return (
    <g
      data-source={link.source}
      data-target={link.target}
      data-edge-id={link.selection.kind === "edge" ? link.selection.id : undefined}
      data-change={change}
      data-carry-id={link.carry ? link.source : undefined}
      aria-label={label}
      {...interaction.group}
    >
      <title>{label}</title>
      <DagEdge
        points={link.points}
        color={style.color}
        dashed={link.carry}
        width={style.width}
        highlighted={active}
        opacity={style.opacity}
        {...interaction.edge}
      />
    </g>
  );
}
