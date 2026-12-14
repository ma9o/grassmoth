import type {
  DynamicalModelSpec,
  IndicatorEmpiricalProfile,
  IndicatorId,
} from "@grassmoth/api-types";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { DrawsChart } from "@/components/charts/draws-chart";
import { profileSummary } from "@/components/charts/profile-strip";
import {
  type ArmChoice,
  dataComparisonChart,
  pathLayers,
} from "@/components/charts/series-adapters";
import { SpecLawChart } from "@/components/charts/spec-chart";
import { INDICATOR_LINE_HEIGHT, type IndicatorBox } from "@/lib/dag/indicator-layout";
import { DAG_COLORS } from "@/lib/dag/palette";
import type { FocusedParts, GraphFocus } from "@/lib/dag/selection";
import type { PreparedHistoryView } from "@/lib/hooks/use-visuals";
import type { DataComparisonView, DataVariableView } from "@/lib/model-asset/data-comparison";
import type { PathSeriesView, SimulationPathsView } from "@/lib/model-asset/result-values";
import { humanize } from "@/lib/model-asset/selection";
import { preparedTimeWindow } from "./layered-card-strip";
import { WarningMark } from "./layered-graph-marks";
import { glyphControls, type SpecView } from "./layered-spec-glyphs";

export interface IndicatorActionView {
  readonly prepared: ReadonlyMap<IndicatorId, IndicatorEmpiricalProfile> | null;
  readonly preparedHistories: ReadonlyMap<IndicatorId, PreparedHistoryView> | null;
  readonly modelWindow: DynamicalModelSpec["time"]["window"] | undefined;
  readonly simulationPaths: SimulationPathsView | null;
  readonly simulationArms: ArmChoice;
  readonly dataDiff: DataComparisonView | null;
  readonly failuresFor: (id: IndicatorId) => readonly string[];
  readonly zoom: number;
}

function indicatorOpacity({
  focused,
  lit,
  selected,
  absentFromDiff,
  absentFromPrepared,
}: {
  readonly focused: boolean;
  readonly lit: boolean;
  readonly selected: boolean;
  readonly absentFromDiff: boolean;
  readonly absentFromPrepared: boolean;
}): number {
  if (selected) return 1;
  if (focused) return lit ? 1 : 0.28;
  if (absentFromDiff) return 0.3;
  if (absentFromPrepared) return 0.5;
  return 1;
}

function IndicatorChartBody({
  box,
  chartTop,
  variable,
  readings,
  preparedHistory,
  profile,
  actionView,
}: {
  readonly box: IndicatorBox;
  readonly chartTop: number;
  readonly variable: DataVariableView | undefined;
  readonly readings: PathSeriesView | undefined;
  readonly preparedHistory: PreparedHistoryView | undefined;
  readonly profile: IndicatorEmpiricalProfile | undefined;
  readonly actionView: IndicatorActionView;
}) {
  const { simulationPaths, simulationArms, modelWindow, zoom } = actionView;
  if (variable) {
    return (
      <foreignObject
        x={8}
        y={chartTop}
        width={box.width - 16}
        height={box.chartHeight}
        pointerEvents="none"
      >
        <DrawsChart
          {...dataComparisonChart(variable)}
          height={box.chartHeight}
          resolution={zoom}
          compact
        />
      </foreignObject>
    );
  }
  if (readings && simulationPaths) {
    return (
      <foreignObject
        x={8}
        y={chartTop}
        width={box.width - 16}
        height={box.chartHeight}
        pointerEvents="none"
      >
        <DrawsChart
          compact
          height={box.chartHeight}
          resolution={zoom}
          times={simulationPaths.times}
          timeOrigin={simulationPaths.time_origin}
          layers={pathLayers(readings, simulationArms, true)}
          frame={readings.frame}
          levels={readings.levels}
          label={`${humanize(readings.label)}: saved readings`}
        />
      </foreignObject>
    );
  }
  if (preparedHistory) {
    return (
      <foreignObject
        x={8}
        y={chartTop}
        width={box.width - 16}
        height={box.chartHeight}
        pointerEvents="none"
      >
        <DrawsChart
          compact
          height={box.chartHeight}
          resolution={zoom}
          times={preparedHistory.times}
          timeOrigin={preparedHistory.time_origin}
          layers={[]}
          observed={{
            label: preparedHistory.label,
            values: preparedHistory.values,
            supportStart: preparedHistory.support_start,
            supportEnd: preparedHistory.support_end,
          }}
          levels={preparedHistory.levels}
          timeWindow={preparedTimeWindow(preparedHistory, modelWindow)}
          label={`${humanize(preparedHistory.label)}: prepared observations`}
        />
      </foreignObject>
    );
  }
  if (profile) {
    return (
      <text
        x={10}
        y={chartTop + box.chartHeight / 2}
        fontSize={8.5}
        fill={cssColor(CHART_COLORS.axis)}
        pointerEvents="none"
      >
        {profile.n_obs === 0 ? "No finite observations" : "Loading observations…"}
      </text>
    );
  }
  return (
    <foreignObject
      x={8}
      y={chartTop}
      width={box.width - 16}
      height={box.chartHeight}
      pointerEvents="none"
    >
      <SpecLawChart
        law={box.distribution.law}
        width={box.width - 16}
        height={box.chartHeight}
        captions={false}
        retained={box.distribution.law.retained}
      />
    </foreignObject>
  );
}

function indicatorTitle({
  box,
  variable,
  readings,
  profile,
  failures,
}: {
  readonly box: IndicatorBox;
  readonly variable: DataVariableView | undefined;
  readonly readings: PathSeriesView | undefined;
  readonly profile: IndicatorEmpiricalProfile | undefined;
  readonly failures: readonly string[];
}): string {
  const glyph = box.distribution;
  if (variable) {
    return failures.length > 0
      ? `${glyph.label} · ${failures.join("; ")}`
      : `${glyph.label} · data comparison`;
  }
  if (readings) return `${glyph.label} · saved simulation readings`;
  if (profile) return `${glyph.label} · ${profileSummary(profile, glyph.law.scale)}`;
  return [glyph.label, glyph.law.family, glyph.law.label].join(" · ");
}

function IndicatorNode({
  box,
  spec,
  focused,
  onFocus,
  actionView,
}: {
  readonly box: IndicatorBox;
  readonly spec: SpecView;
  readonly focused: FocusedParts | null;
  readonly onFocus: (focus: GraphFocus | null) => void;
  readonly actionView: IndicatorActionView;
}) {
  const glyph = box.distribution;
  const controls = glyphControls(spec, glyph);
  const selected = controls["aria-pressed"];
  const lit = focused?.indicators.has(box.id) ?? false;
  const hover = (active: boolean) => onFocus(active ? glyph.selection : null);
  const lines = [...box.name, ...box.caption];
  const chartTop = box.height - box.chartHeight - 4;
  const variable = actionView.dataDiff?.variables.find((item) => item.indicator_id === box.id);
  const readings = actionView.dataDiff ? undefined : actionView.simulationPaths?.indicators[box.id];
  const preparedHistory =
    actionView.dataDiff || readings ? undefined : actionView.preparedHistories?.get(box.id);
  const profile = actionView.dataDiff || readings ? undefined : actionView.prepared?.get(box.id);
  const failures = actionView.failuresFor(box.id);
  const opacity = indicatorOpacity({
    focused: focused !== null,
    lit,
    selected,
    absentFromDiff: actionView.dataDiff !== null && variable === undefined,
    absentFromPrepared:
      actionView.dataDiff === null &&
      readings === undefined &&
      actionView.prepared !== null &&
      profile === undefined,
  });
  return (
    <g
      {...controls}
      onPointerEnter={() => hover(true)}
      onPointerLeave={() => hover(false)}
      onFocus={() => hover(true)}
      onBlur={() => hover(false)}
      opacity={opacity}
      data-node-id={box.id}
      transform={`translate(${box.x},${box.y})`}
      aria-label={`${glyph.label} reading distribution`}
    >
      <title>{indicatorTitle({ box, variable, readings, profile, failures })}</title>
      <rect
        width={box.width}
        height={box.height}
        rx={8}
        stroke={selected ? "var(--primary)" : DAG_COLORS.line2}
        fill="var(--card)"
        strokeWidth={selected ? 2 : 1.15}
        filter="url(#dag-card-shadow)"
      />
      <text x={10} y={16}>
        {lines.map((line, i) => (
          <tspan
            // eslint-disable-next-line react/no-array-index-key -- Positions identify wrapped lines in one SVG text run.
            key={i}
            x={10}
            dy={i === 0 ? 0 : INDICATOR_LINE_HEIGHT}
            fontSize={i < box.name.length ? 12 : 9.5}
            fontWeight={i < box.name.length ? 650 : 450}
            fill={i < box.name.length ? DAG_COLORS.ink : DAG_COLORS.slate}
          >
            {line}
          </tspan>
        ))}
      </text>
      <IndicatorChartBody
        box={box}
        chartTop={chartTop}
        variable={variable}
        readings={readings}
        preparedHistory={preparedHistory}
        profile={profile}
        actionView={actionView}
      />
      <WarningMark x={box.width - 17} y={5} failures={failures} />
    </g>
  );
}

export function IndicatorNodes({
  boxes,
  spec,
  focused,
  onFocus,
  actionView,
}: {
  readonly boxes: readonly IndicatorBox[];
  readonly spec: SpecView;
  readonly focused: FocusedParts | null;
  readonly onFocus: (focus: GraphFocus | null) => void;
  readonly actionView: IndicatorActionView;
}) {
  return (
    <>
      {boxes.map((box) => (
        <IndicatorNode
          key={box.id}
          box={box}
          spec={spec}
          focused={focused}
          onFocus={onFocus}
          actionView={actionView}
        />
      ))}
    </>
  );
}
