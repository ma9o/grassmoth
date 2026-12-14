import type {
  DynamicalModelSpec,
  IndicatorEmpiricalProfile,
  IndicatorSpec,
} from "@grassmoth/api-types";
import type { ReactNode } from "react";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { type DrawLayer, DrawsChart } from "@/components/charts/draws-chart";
import { compactBoundsFor } from "@/components/charts/draws-overlay";
import { type Domain, extentOf, linearScale, padDomain } from "@/components/charts/plot-geometry";
import { type ArmChoice, pathLayers } from "@/components/charts/series-adapters";
import type { GraphDensity } from "@/lib/dag/build-layered-causal-graph";
import type { PreparedHistoryView } from "@/lib/hooks/use-visuals";
import { durationDays } from "@/lib/model-asset/model-draws";
import type { PathSeriesView, SimulationPathsView } from "@/lib/model-asset/result-values";
import { humanize } from "@/lib/model-asset/selection";
import type { StateTrajectory } from "@/lib/model-asset/spec-trajectories";

const DAY_MS = 86_400_000;

/** Shared calendar span combining the model window with all recorded points so outliers stay visible. */
export function preparedTimeWindow(
  history: PreparedHistoryView,
  modelWindow: DynamicalModelSpec["time"]["window"] | undefined,
): Domain | null {
  const points: (number | null)[] = [
    ...history.times,
    ...history.support_start,
    ...history.support_end,
  ];
  if (modelWindow) {
    const startMs = Date.parse(modelWindow.start);
    const originMs = Date.parse(history.time_origin);
    if (Number.isFinite(startMs) && Number.isFinite(originMs)) {
      const startDay = (startMs - originMs) / DAY_MS;
      points.push(startDay, startDay + durationDays(modelWindow.horizon));
    }
  }
  return extentOf(points);
}

/** Where a chart sits inside a card or a chip. */
export interface Box {
  readonly x: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

export interface StateGeometry {
  readonly width: number;
  readonly height: number;
  readonly title: {
    readonly band: number;
    readonly y: number;
    readonly size: number;
    readonly length: number;
  };
  readonly pillY: number;
  readonly strip: Box;
}

/** Where a card's own column draws its title and chart strip. */
export function stateGeometry(density: GraphDensity): StateGeometry {
  const { width, title, strip, height } = density.state;
  const x = 14;
  const stripWidth = width - 2 * x;
  return {
    width,
    height,
    title: { band: title, y: 24, size: 13, length: 29 },
    pillY: 8,
    strip: { x, top: title, width: stripWidth, height: strip },
  };
}

/** A dated event on a chart's time axis. */
export interface CardMarker {
  readonly time: number;
  readonly label: string;
}

/** Dated markers drawn by the card itself, so each keeps its own label at any zoom. */
function CardMarkers({
  box,
  times,
  markers,
  leftInset = 1,
  rightInset = 1,
}: {
  readonly box: Box;
  readonly times: readonly number[];
  readonly markers: readonly CardMarker[];
  readonly leftInset?: number;
  readonly rightInset?: number;
}) {
  const domain = extentOf(times);
  if (!domain || markers.length === 0) return null;
  const x = linearScale(domain[0] === domain[1] ? padDomain(domain) : domain, [
    box.x + leftInset,
    box.x + box.width - rightInset,
  ]);
  return (
    <g pointerEvents="none">
      {markers.map((marker) => (
        <g key={`${marker.time}-${marker.label}`} role="img" aria-label={marker.label}>
          <title>{marker.label}</title>
          <line
            x1={x(marker.time)}
            x2={x(marker.time)}
            y1={box.top}
            y2={box.top + box.height}
            stroke={cssColor(CHART_COLORS.intervened)}
            strokeDasharray="3 3"
            strokeWidth={0.8}
          />
        </g>
      ))}
    </g>
  );
}

/** A chart's frame inside a card or a chip; the chart takes no pointer events of its own. */
export function ChartFrame({ box, children }: { readonly box: Box; readonly children: ReactNode }) {
  return (
    <foreignObject x={box.x} y={box.top} width={box.width} height={box.height} pointerEvents="none">
      {children}
    </foreignObject>
  );
}

/** A construct's simulated draws, with its dated assignments marked. */
export function SimulatedDraws({
  box,
  paths,
  series,
  markers,
  zoom,
  arms = "both",
}: {
  readonly box: Box;
  readonly paths: SimulationPathsView;
  readonly series: PathSeriesView;
  readonly markers: readonly CardMarker[];
  readonly zoom: number;
  readonly arms?: ArmChoice;
}) {
  const layers = pathLayers(series, arms, false);
  const limits =
    series.frame ?? extentOf(layers.flatMap((layer) => layer.rows.flatMap((row) => row.values)));
  const compactBounds = compactBoundsFor(box, limits, series.levels);
  return (
    <>
      <CardMarkers
        box={box}
        times={paths.times}
        markers={markers}
        leftInset={compactBounds ? compactBounds.leftMargin : 1}
        rightInset={compactBounds ? 2 : 1}
      />
      <ChartFrame box={box}>
        <DrawsChart
          compact
          height={box.height}
          resolution={zoom}
          times={paths.times}
          timeOrigin={paths.time_origin}
          layers={layers}
          frame={series.frame}
          levels={series.levels}
          label={`${humanize(series.label)}: ${series.action.length} individual simulation draws`}
        />
      </ChartFrame>
    </>
  );
}

type TrajectoryPaths = Extract<StateTrajectory, { readonly kind: "paths" }>;

const trajectoryLayerCache = new WeakMap<TrajectoryPaths, readonly DrawLayer[]>();

function trajectoryLayers(trajectory: TrajectoryPaths): readonly DrawLayer[] {
  const cached = trajectoryLayerCache.get(trajectory);
  if (cached) return cached;
  const layers: readonly DrawLayer[] = [
    {
      key: "trajectory",
      label: trajectory.retained ? "Posterior" : "Prior",
      color: trajectory.retained ? CHART_COLORS.posterior : CHART_COLORS.prior,
      rows: trajectory.rows.map((values, index) => ({
        key: `draw-${index}`,
        label: `draw ${index + 1}`,
        values,
      })),
      points: trajectory.times.length === 1,
    },
  ];
  trajectoryLayerCache.set(trajectory, layers);
  return layers;
}

/** Saved state trajectories over time: authored schedules in prior ink, retained posteriors in posterior ink. */
export function TrajectoryDraws({
  trajectory,
  height,
  zoom,
}: {
  readonly trajectory: TrajectoryPaths;
  readonly height: number;
  readonly zoom: number;
}) {
  return (
    <DrawsChart
      compact
      height={height}
      resolution={zoom}
      times={trajectory.times}
      timeOrigin={trajectory.timeOrigin === "relative" ? null : trajectory.timeOrigin}
      layers={trajectoryLayers(trajectory)}
      label={trajectory.label}
    />
  );
}

/** A prepared indicator with the empirical profile its data preparation recorded. */
export interface PreparedRow {
  readonly indicator: IndicatorSpec;
  readonly profile: IndicatorEmpiricalProfile;
}
