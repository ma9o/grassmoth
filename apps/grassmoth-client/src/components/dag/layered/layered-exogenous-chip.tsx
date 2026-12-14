import { DrawsChart } from "@/components/charts/draws-chart";
import { profileSummary } from "@/components/charts/profile-strip";
import { dataComparisonChart } from "@/components/charts/series-adapters";
import type { GraphDensity } from "@/lib/dag/build-layered-causal-graph";
import type { ConstructStatus } from "@/lib/dag/construct-statuses";
import { DAG_COLORS } from "@/lib/dag/palette";
import type { DataComparisonView } from "@/lib/model-asset/data-comparison";
import { humanize } from "@/lib/model-asset/selection";
import { measurementScale } from "@/lib/model-asset/value-scale";
import {
  type Box,
  ChartFrame,
  type PreparedRow,
  preparedTimeWindow,
  SimulatedDraws,
  TrajectoryDraws,
} from "./layered-card-strip";
import {
  activateOnKeyboard,
  assignmentLabel,
  CHIP_PILL_WIDTH,
  LayerPill,
  pillWidth,
  statusAccent,
  truncate,
  WarningMark,
} from "./layered-graph-marks";
import type { ConstructState, StateView } from "./layered-state-column";

function ChipComparisonChart({
  view,
  state,
  dataDiff,
  box,
}: {
  readonly view: StateView;
  readonly state: ConstructState;
  readonly dataDiff: DataComparisonView;
  readonly box: Box;
}) {
  const shown = state.indicators.flatMap((indicator) => {
    const variable = dataDiff.variables.find(
      (item) => item.indicator_id === indicator.observation.id,
    );
    return variable ? [{ indicator, variable }] : [];
  });
  const first = shown[0];
  if (!first) return null;
  const select = () => view.selectIndicator(first.indicator.observation.id);
  return (
    <g
      role="button"
      tabIndex={0}
      aria-label={`${humanize(first.indicator.observation.name)} comparison`}
      onClick={(event) => {
        event.stopPropagation();
        select();
      }}
      onKeyDown={(event) => {
        event.stopPropagation();
        activateOnKeyboard(event, select);
      }}
    >
      <title>{shown.map(({ indicator }) => humanize(indicator.observation.name)).join(", ")}</title>
      <ChartFrame box={box}>
        <DrawsChart
          {...dataComparisonChart(first.variable)}
          height={box.height}
          resolution={view.zoom}
          compact
        />
      </ChartFrame>
    </g>
  );
}

function ChipPreparedChart({
  view,
  prepared,
  box,
}: {
  readonly view: StateView;
  readonly prepared: readonly PreparedRow[];
  readonly box: Box;
}) {
  const first = prepared[0];
  if (!first) return null;
  const id = first.indicator.observation.id;
  const history = view.preparedHistories?.get(id);
  const select = () => view.selectIndicator(id);
  return (
    <g
      role="button"
      tabIndex={0}
      aria-label={`${humanize(first.indicator.observation.name)} prepared observations`}
      style={{ cursor: "pointer" }}
      onClick={(event) => {
        event.stopPropagation();
        select();
      }}
      onKeyDown={(event) => {
        event.stopPropagation();
        activateOnKeyboard(event, select);
      }}
    >
      <title>
        {prepared
          .map(
            ({ indicator, profile }) =>
              `${humanize(indicator.observation.name)} · ${profileSummary(profile, measurementScale(indicator.observation.measurement))}`,
          )
          .join("\n")}
      </title>
      <rect x={box.x} y={box.top} width={box.width} height={box.height} fill="transparent" />
      {history && (
        <ChartFrame box={box}>
          <DrawsChart
            compact
            height={box.height}
            resolution={view.zoom}
            times={history.times}
            timeOrigin={history.time_origin}
            layers={[]}
            observed={{
              label: history.label,
              values: history.values,
              supportStart: history.support_start,
              supportEnd: history.support_end,
            }}
            levels={history.levels}
            timeWindow={preparedTimeWindow(history, view.modelWindow)}
            label={`${humanize(history.label)}: prepared observations`}
          />
        </ChartFrame>
      )}
    </g>
  );
}

/** An exogenous construct's one chart: compared data, simulated draws, prepared profile or schedule. */
function ChipChart({
  view,
  state,
  box,
}: {
  readonly view: StateView;
  readonly state: ConstructState;
  readonly box: Box;
}) {
  const { zoom, dataDiff, simulationPaths } = view;
  const { construct, indicators, prepared } = state;
  if (
    dataDiff &&
    indicators.some((indicator) =>
      dataDiff.variables.some((item) => item.indicator_id === indicator.observation.id),
    )
  ) {
    return <ChipComparisonChart view={view} state={state} dataDiff={dataDiff} box={box} />;
  }
  const series = simulationPaths?.states[construct.id];
  if (series) {
    return (
      <SimulatedDraws
        box={box}
        paths={simulationPaths}
        series={series}
        markers={state.markers}
        zoom={zoom}
        arms={view.simulationArms}
      />
    );
  }
  if (prepared.length > 0) return <ChipPreparedChart view={view} prepared={prepared} box={box} />;
  const trajectory = view.spec?.plots.trajectories.get(construct.id);
  if (trajectory?.kind === "paths") {
    return (
      <ChartFrame box={box}>
        <TrajectoryDraws trajectory={trajectory} height={box.height} zoom={zoom} />
      </ChartFrame>
    );
  }
  return null;
}

function chipOpacity(dimmed: boolean, receded: boolean, selected: boolean): number {
  if (dimmed) return 0.24;
  if (receded && !selected) return 0.52;
  return 1;
}

/** An exogenous construct as a chip: its name and its path on one line. */
export function ExogenousChip({
  density,
  view,
  state,
  status,
  failures,
  timeOrigin,
  selected,
  dimmed,
  receded = false,
  onSelect,
}: {
  readonly density: GraphDensity;
  readonly view: StateView;
  readonly state: ConstructState;
  readonly status: ConstructStatus | undefined;
  readonly failures: readonly string[];
  readonly timeOrigin: string | null;
  readonly selected: boolean;
  readonly dimmed: boolean;
  readonly receded?: boolean;
  readonly onSelect: () => void;
}) {
  const { construct, assignments } = state;
  const { width: chipWidth, height: chipHeight } = density.chip;
  const size = 11;
  const chart = 70;
  const chartX = chipWidth - 11 - (failures.length > 0 ? 16 : 0) - chart;
  const badge = assignments.length > 0 ? String(assignments.length) : null;
  const labelEnd = (badge ? chartX - 6 - pillWidth(badge, CHIP_PILL_WIDTH) : chartX) - 6;
  const label = truncate(
    humanize(construct.name),
    Math.max(4, Math.floor((labelEnd - 22) / (size * 0.56))),
  );
  const accent = badge ? DAG_COLORS.intervention : (statusAccent(status) ?? DAG_COLORS.line2);
  return (
    <g
      opacity={chipOpacity(dimmed, receded, selected)}
      role="button"
      aria-pressed={selected}
      aria-label={humanize(construct.name)}
      tabIndex={0}
      style={{ cursor: "pointer" }}
      onClick={onSelect}
      onKeyDown={(event) => activateOnKeyboard(event, onSelect)}
    >
      <rect
        width={chipWidth}
        height={chipHeight}
        rx={chipHeight / 2}
        fill={DAG_COLORS.col}
        stroke={selected ? "var(--primary)" : accent}
        strokeWidth={selected ? 2.2 : 1.2}
        filter="url(#dag-card-shadow)"
      />
      <circle cx={13} cy={chipHeight / 2} r={2.6} fill={DAG_COLORS.slate} fillOpacity={0.75} />
      <text
        x={21}
        y={chipHeight / 2 + size * 0.35}
        fontSize={size}
        fontWeight={600}
        fill={DAG_COLORS.ink}
      >
        {label}
      </text>
      {badge && timeOrigin !== null && (
        <LayerPill
          x={chartX - 6}
          y={chipHeight / 2 - 8.5}
          label={badge}
          color={DAG_COLORS.intervention}
          minWidth={CHIP_PILL_WIDTH}
          description={`${badge} assignment${assignments.length === 1 ? "" : "s"}: ${assignments
            .map((event) => assignmentLabel(event, timeOrigin))
            .join("; ")}`}
        />
      )}
      <ChipChart
        view={view}
        state={state}
        box={{ x: chartX, top: 5, width: chart, height: chipHeight - 10 }}
      />
      <WarningMark x={chipWidth - 22} y={chipHeight / 2 - 6} failures={failures} />
    </g>
  );
}
