import type {
  ConstructSpec,
  DynamicalModelSpec,
  IndicatorId,
  IndicatorSpec,
  StateAssignment,
} from "@grassmoth/api-types";
import type { ArmChoice } from "@/components/charts/series-adapters";
import type { PreparedHistoryView } from "@/lib/hooks/use-visuals";
import type { DataComparisonView } from "@/lib/model-asset/data-comparison";
import type { SimulationPathsView } from "@/lib/model-asset/result-values";
import {
  type CardMarker,
  ChartFrame,
  type PreparedRow,
  SimulatedDraws,
  type StateGeometry,
  TrajectoryDraws,
} from "./layered-card-strip";
import { type SpecView, StateLawStrip } from "./layered-spec-glyphs";

/** What every card and chip shows of the viewed state. */
export interface StateView {
  readonly geometry: StateGeometry;
  readonly spec: SpecView | null;
  readonly zoom: number;
  readonly simulationPaths: SimulationPathsView | null;
  readonly simulationArms: ArmChoice;
  readonly preparedHistories: ReadonlyMap<IndicatorId, PreparedHistoryView> | null;
  readonly modelWindow: DynamicalModelSpec["time"]["window"] | undefined;
  readonly dataDiff: DataComparisonView | null;
  readonly selectIndicator: (id: IndicatorSpec["observation"]["id"]) => void;
}

/** One construct's part of the viewed state. */
export interface ConstructState {
  readonly construct: ConstructSpec;
  readonly indicators: readonly IndicatorSpec[];
  readonly prepared: readonly PreparedRow[];
  readonly assignments: readonly StateAssignment[];
  readonly markers: readonly CardMarker[];
}

/** The construct's own output: simulated draws, saved state trajectories, or state laws. */
export function StateColumn({
  view,
  state,
}: {
  readonly view: StateView;
  readonly state: ConstructState;
}) {
  const { geometry, zoom, simulationPaths, spec } = view;
  const { construct } = state;
  const series = simulationPaths?.states[construct.id];
  if (series) {
    return (
      <SimulatedDraws
        box={geometry.strip}
        paths={simulationPaths}
        series={series}
        markers={state.markers}
        zoom={zoom}
        arms={view.simulationArms}
      />
    );
  }
  const trajectory = spec?.plots.trajectories.get(construct.id);
  if (trajectory?.kind === "paths") {
    return (
      <ChartFrame box={geometry.strip}>
        <TrajectoryDraws trajectory={trajectory} height={geometry.strip.height} zoom={zoom} />
      </ChartFrame>
    );
  }
  if (spec) return <StateLawStrip spec={spec} id={construct.id} box={geometry.strip} />;
  return null;
}
