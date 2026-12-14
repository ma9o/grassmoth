"use client";

import type {
  ActionId,
  ConstructSpec,
  IndicatorEmpiricalProfile,
  IndicatorId,
  IndicatorSpec,
  ModelSnapshot,
} from "@grassmoth/api-types";
import { useMemo } from "react";
import type { ArmChoice } from "@/components/charts/series-adapters";
import type { LayeredGraphNodeMeta } from "@/lib/dag/build-layered-causal-graph";
import { INDICATOR_LAW_HEIGHT, type IndicatorStackStyle } from "@/lib/dag/indicator-layout";
import { COMPARISON_COLORS } from "@/lib/dag/palette";
import {
  CANVAS_PADDING,
  type LayeredGraphOptions,
  useLayeredGraph,
} from "@/lib/dag/use-layered-graph";
import type { PreparedHistoryView } from "@/lib/hooks/use-visuals";
import type { DataComparisonView, DataVariableView } from "@/lib/model-asset/data-comparison";
import { entityFailures } from "@/lib/model-asset/inspector";
import type { SimulationPathsView } from "@/lib/model-asset/result-values";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { glyphKey, viewedSpecPlots } from "@/lib/model-asset/spec-plots";
import { DagCanvasFrame, DagSvg } from "../core/dag-canvas";
import { DagZoomControls } from "../core/dag-zoom-controls";
import { type PreparedRow, stateGeometry } from "./layered-card-strip";
import { LayeredComparisonOverlay } from "./layered-comparison-overlay";
import { ConstructCard } from "./layered-construct-card";
import { ExogenousChip } from "./layered-exogenous-chip";
import { FunctionNode, SpecConnection } from "./layered-function-nodes";
import { assignmentLabel } from "./layered-graph-marks";
import { type IndicatorActionView, IndicatorNodes } from "./layered-indicator-nodes";
import type { SpecView } from "./layered-spec-glyphs";
import { type ConstructState, StateColumn, type StateView } from "./layered-state-column";

export interface LayeredCausalGraphProps extends LayeredGraphOptions {
  readonly simulationPaths?: SimulationPathsView | null;
  readonly simulationArms?: ArmChoice;
  readonly preparedHistories?: ReadonlyMap<IndicatorId, PreparedHistoryView> | null;
  readonly dataDiff?: DataComparisonView | null;
  readonly onSelect: (selection: EntitySelection | null) => void;
  /** The action whose version is viewed; a data preparation shows each node's prepared data. */
  readonly step?: ActionId | null;
}

/** The indicators a data preparation profiled, each with its profile. */
function preparedRows(
  modelSnapshot: ModelSnapshot,
  indicators: readonly IndicatorSpec[],
): readonly PreparedRow[] {
  return indicators.flatMap((indicator) => {
    const profile = modelSnapshot.profile?.indicators[indicator.observation.id]?.profile;
    return profile ? [{ indicator, profile }] : [];
  });
}

function predictiveFailures(variable: DataVariableView | undefined): readonly string[] {
  const evaluation = variable?.predictive?.evaluation ?? null;
  if (!evaluation || "kind" in evaluation) return [];
  return evaluation.findings
    .filter((finding) => finding.kind !== "evaluated" || finding.outcome !== "passed")
    .map((finding) => (finding.kind === "evaluated" ? finding.evidence.note : finding.detail));
}

function buildIndicatorStyle(
  dataDiff: DataComparisonView | null,
  simulationPaths: SimulationPathsView | null,
  profile: ModelSnapshot["profile"],
  step: ActionId | null,
): IndicatorStackStyle {
  if (dataDiff !== null) {
    const byId = new Map(dataDiff.variables.map((variable) => [variable.indicator_id, variable]));
    const observedVsReplicates = (dataDiff.left.length === 1) !== (dataDiff.right.length === 1);
    return {
      chartHeight: INDICATOR_LAW_HEIGHT,
      caption: (id) => {
        const variable = byId.get(id);
        if (!variable) return null;
        return [
          variable.predictive || observedVsReplicates
            ? "Observations vs replicates"
            : "Left vs right histories",
        ];
      },
    };
  }
  if (simulationPaths !== null) {
    return {
      chartHeight: INDICATOR_LAW_HEIGHT,
      caption: (id) => {
        const readings = simulationPaths.indicators[id];
        if (!readings) return null;
        return [readings.reference.length > 0 ? "Action vs reference" : "Simulated readings"];
      },
    };
  }
  if (step === "prepare_data") {
    return {
      chartHeight: INDICATOR_LAW_HEIGHT,
      caption: (id) => {
        const empirical = profile?.indicators[id]?.profile;
        return empirical ? [`Prepared · n = ${empirical.n_obs.toLocaleString()}`] : null;
      },
    };
  }
  return { chartHeight: INDICATOR_LAW_HEIGHT };
}

function isCompared(construct: ConstructSpec, dataDiff: DataComparisonView | null): boolean {
  return (
    dataDiff !== null &&
    construct.indicators.some((indicator) =>
      dataDiff.variables.some((variable) => variable.indicator_id === indicator.observation.id),
    )
  );
}

function nodeFailures(
  meta: LayeredGraphNodeMeta,
  modelSnapshot: ModelSnapshot,
  step: ActionId | null,
  indicatorFailures: (id: IndicatorId) => readonly string[],
): readonly string[] {
  if (step === "data_diff" || step === "prepare_data") {
    return meta.kind === "exogenous"
      ? meta.construct.indicators.flatMap((i) => indicatorFailures(i.observation.id))
      : [];
  }
  return entityFailures(modelSnapshot, meta.construct, step);
}

/**
 * The state the selected action left, one part at a glance. Every action uses the unified spec
 * layout: exogenous chips above their first effect, mechanism functions before the states they
 * drive, and indicator nodes indented below each endogenous state.
 * States show their own laws, retained trajectories, or simulated draws; indicator nodes show
 * their reading law, prepared profile, simulated readings, or compared histories.
 */
export function LayeredCausalGraph({
  modelSnapshot,
  entities,
  simulation = null,
  simulationPaths = null,
  simulationArms = "both",
  preparedHistories = null,
  dataDiff = null,
  comparison = null,
  selection,
  onSelect,
  step = null,
}: LayeredCausalGraphProps) {
  const plots = viewedSpecPlots(modelSnapshot);
  const indicatorStyle = useMemo(
    () => buildIndicatorStyle(dataDiff, simulationPaths, modelSnapshot.profile, step),
    [dataDiff, simulationPaths, modelSnapshot.profile, step],
  );
  const {
    setHovered,
    zoom,
    setZoom,
    fitToPane,
    paneRef,
    pane,
    outcome,
    topology,
    authored,
    nodes,
    width,
    difference,
    nodeStatuses,
    indicatorsByConstruct,
    simulationResult,
    focused,
  } = useLayeredGraph(
    { modelSnapshot, entities, simulation, comparison, selection },
    plots,
    indicatorStyle,
  );
  const { density } = topology;
  const selectedNode =
    selection?.kind === "construct" && selection.glyph === undefined ? selection.id : null;
  const timeOrigin = simulationResult?.evidence.time_origin ?? null;
  const selectedKey = selection ? glyphKey(selection) : null;
  const selectNode = (node: EntitySelection) =>
    onSelect(selectedKey === glyphKey(node) ? null : node);
  const spec: SpecView | null = plots ? { plots, selected: selectedKey, select: selectNode } : null;
  const modelWindow = modelSnapshot.dynamical_model_spec?.time.window;
  const view: StateView = {
    spec,
    geometry: stateGeometry(density),
    zoom,
    simulationPaths,
    simulationArms,
    preparedHistories,
    modelWindow,
    dataDiff,
    selectIndicator: (id) => onSelect({ kind: "indicator", id }),
  };

  const preparedByIndicator = useMemo((): ReadonlyMap<
    IndicatorId,
    IndicatorEmpiricalProfile
  > | null => {
    if (step !== "prepare_data") return null;
    return new Map(
      entities.indicators.flatMap((indicator) => {
        const profile = modelSnapshot.profile?.indicators[indicator.observation.id]?.profile;
        return profile ? [[indicator.observation.id, profile] as const] : [];
      }),
    );
  }, [step, entities.indicators, modelSnapshot.profile]);

  const indicatorFailures = (id: IndicatorId): readonly string[] => {
    const indicator = entities.indicatorById.get(id);
    const own = indicator ? entityFailures(modelSnapshot, indicator, step) : [];
    if (!dataDiff) return own;
    const variable = dataDiff.variables.find((item) => item.indicator_id === id);
    return [...own, ...predictiveFailures(variable)];
  };

  const indicatorActionView: IndicatorActionView = {
    prepared: preparedByIndicator,
    preparedHistories,
    modelWindow,
    simulationPaths,
    simulationArms,
    dataDiff,
    failuresFor: indicatorFailures,
    zoom,
  };

  const observationAction = dataDiff !== null || step === "prepare_data";

  /** What a construct shows for the viewed state: its data, draws or laws. */
  const stateOf = (construct: ConstructSpec): ConstructState => {
    const indicators = indicatorsByConstruct.get(construct.id) ?? [];
    const assignments =
      simulationResult?.evidence.assignments.filter((event) => event.target === construct.id) ?? [];
    return {
      construct,
      indicators,
      prepared: step === "prepare_data" ? preparedRows(modelSnapshot, indicators) : [],
      assignments,
      markers:
        timeOrigin === null
          ? []
          : assignments.map((event) => ({
              time: event.time,
              label: assignmentLabel(event, timeOrigin),
            })),
    };
  };

  const canvas = (
    <DagCanvasFrame onBackgroundClick={() => onSelect(null)}>
      <DagSvg
        contentWidth={difference.width + CANVAS_PADDING * 2}
        contentHeight={difference.height + CANVAS_PADDING * 2}
        zoom={zoom}
        style={{
          marginLeft: Math.max(0, (pane.width - 6 - (width + CANVAS_PADDING * 2) * zoom) / 2),
          overflow: "visible",
        }}
        role="group"
        aria-label="Layered causal graph"
      >
        <defs>
          <filter id="dag-card-shadow" x="-6%" y="-6%" width="112%" height="118%">
            <feDropShadow
              dx="0"
              dy="1.2"
              stdDeviation="1.6"
              floodColor="#0f172a"
              floodOpacity="0.065"
            />
          </filter>
        </defs>
        <g transform={`translate(${CANVAS_PADDING},${CANVAS_PADDING})`}>
          {authored?.links.map((link) => (
            <SpecConnection
              key={`${link.source}>${link.target}>${link.selection.id}`}
              link={link}
              labels={authored.labels}
              focused={focused}
              selection={selection}
              change={
                link.selection.kind === "edge"
                  ? difference.edgeChanges.get(link.selection.id)
                  : undefined
              }
              zoom={zoom}
              receded={observationAction}
              onSelect={selectNode}
              onFocus={setHovered}
            />
          ))}

          {nodes.map((node) => {
            const meta = topology.nodeMeta.get(node.id);
            if (!meta) return null;
            const { construct } = meta;
            const boxes = authored?.indicators.get(construct.id);
            const constructChange = difference.constructChanges.get(construct.id);
            const dimmed = focused !== null && !focused.constructs.has(construct.id);
            const selected = selectedNode === construct.id;
            const select = () => selectNode({ kind: "construct", id: construct.id });
            const status = nodeStatuses.get(construct.id) ?? undefined;
            const state = stateOf(construct);
            const failures = nodeFailures(
              meta,
              modelSnapshot,
              dataDiff === null ? step : "data_diff",
              indicatorFailures,
            );
            const chipReceded =
              (dataDiff !== null && !isCompared(construct, dataDiff)) ||
              (step === "prepare_data" && state.prepared.length === 0);
            return (
              <g
                key={node.id}
                data-node-id={node.id}
                data-change={constructChange}
                transform={`translate(${node.x},${node.y})`}
              >
                {meta.kind === "exogenous" ? (
                  <ExogenousChip
                    density={density}
                    view={view}
                    state={state}
                    status={status}
                    failures={failures}
                    timeOrigin={timeOrigin}
                    selected={selected}
                    dimmed={dimmed}
                    receded={chipReceded && focused === null}
                    onSelect={select}
                  />
                ) : (
                  <ConstructCard
                    construct={construct}
                    width={node.width}
                    height={node.height}
                    geometry={view.geometry}
                    isOutcome={construct.id === outcome}
                    failures={failures}
                    status={status}
                    assignments={state.assignments}
                    timeOrigin={timeOrigin}
                    selected={selected}
                    dimmed={dimmed}
                    receded={observationAction && focused === null}
                    onSelect={select}
                  >
                    <StateColumn view={view} state={state} />
                  </ConstructCard>
                )}
                {spec && boxes && (
                  <IndicatorNodes
                    boxes={boxes}
                    spec={spec}
                    focused={focused}
                    onFocus={setHovered}
                    actionView={indicatorActionView}
                  />
                )}
                {constructChange !== undefined && (
                  <rect
                    x={-2.5}
                    y={-2.5}
                    width={node.width + 5}
                    height={node.height + 5}
                    rx={meta.kind === "exogenous" ? node.height / 2 + 2.5 : 12}
                    fill={COMPARISON_COLORS[constructChange]}
                    fillOpacity={0.045}
                    stroke={COMPARISON_COLORS[constructChange]}
                    strokeWidth={Math.min(2.8, 1.45 / zoom)}
                    pointerEvents="none"
                  />
                )}
              </g>
            );
          })}
          {authored &&
            spec &&
            authored.functions.map((box) => {
              const owner = box.glyph.selection;
              const edge = owner.kind === "edge" ? entities.edgeById.get(owner.id) : undefined;
              return (
                <FunctionNode
                  key={box.id}
                  box={box}
                  spec={spec}
                  focused={focused}
                  onFocus={setHovered}
                  failures={edge ? entityFailures(modelSnapshot, edge, step) : []}
                  receded={observationAction || step === "simulate"}
                />
              );
            })}
          {comparison && <LayeredComparisonOverlay overlay={difference} zoom={zoom} />}
        </g>
      </DagSvg>
    </DagCanvasFrame>
  );

  return (
    <div ref={paneRef} className="relative flex h-full min-h-0 flex-col">
      {canvas}
      <div className="absolute right-3 bottom-2.5">
        <DagZoomControls zoom={zoom} onZoomChange={setZoom} onFit={fitToPane} />
      </div>
    </div>
  );
}
