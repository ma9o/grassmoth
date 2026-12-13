"use client";

import type {
  ConstructId,
  IndicatorSpec,
  ModelSnapshot,
  SimulationReport,
} from "@grassmoth/api-types";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ModelEntities } from "@/lib/model-asset/entities";
import type { EntitySelection } from "@/lib/model-asset/selection";
import type { SpecPlots } from "@/lib/model-asset/spec-plots";
import { causalEffect } from "@/lib/simulation-report";
import { buildLayeredCausalGraph } from "./build-layered-causal-graph";
import { type ModelComparison, placeComparisonOverlay } from "./comparison-overlay";
import type { DagLayoutNode } from "./geometry";
import type { IndicatorStackStyle } from "./indicator-layout";
import { availableGraphLayers, graphEntities, graphStatus } from "./layered-model";
import { focusedParts, type GraphFocus } from "./selection";
import { specLayout } from "./spec-layout";

export interface LayeredGraphOptions {
  readonly modelSnapshot: ModelSnapshot;
  readonly entities: ModelEntities;
  /** A simulation of the viewed model revision; its node histories replace the law charts. */
  readonly simulation?: SimulationReport | null;
  readonly comparison?: ModelComparison | null;
  readonly selection: EntitySelection | null;
}

/** Space around the laid-out graph inside the canvas, in layout units. */
export const CANVAS_PADDING = 36;
/** The canvas frame's border and padding, in pixels. */
const FRAME_INSET = 14;
const MIN_ZOOM = 0.08;
const MAX_ZOOM = 1.8;
const EMPTY_NODES: readonly DagLayoutNode[] = [];

/** Derive graph display state from recorded model findings and user interaction. */
export function useLayeredGraph(
  {
    modelSnapshot,
    entities: indexed,
    simulation = null,
    comparison = null,
    selection,
  }: LayeredGraphOptions,
  plots: SpecPlots | null,
  indicatorStyle?: IndicatorStackStyle,
) {
  const visible = useMemo(
    () => new Set(availableGraphLayers(modelSnapshot, simulation)),
    [modelSnapshot, simulation],
  );
  const [manualZoom, setManualZoom] = useState<number | "fit" | null>(null);
  const [hovered, setHovered] = useState<GraphFocus | null>(null);
  const paneRef = useRef<HTMLDivElement>(null);
  const [pane, setPane] = useState({ width: 0, height: 0 });

  const entities = useMemo(() => graphEntities(indexed), [indexed]);
  const outcome =
    causalEffect(simulation)?.outcome ?? modelSnapshot.dynamical_model_spec?.outcome ?? null;
  const topology = useMemo(
    () => buildLayeredCausalGraph(entities.constructs, entities.edges, outcome),
    [entities, outcome],
  );
  const authored = useMemo(
    () => (plots ? specLayout(topology, plots, entities.edges, indicatorStyle) : null),
    [plots, topology, entities.edges, indicatorStyle],
  );
  useEffect(() => {
    const element = paneRef.current;
    if (!element) return;
    const measure = () => {
      const box = element.getBoundingClientRect();
      setPane({ width: box.width, height: box.height });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const nodes = authored?.nodes ?? EMPTY_NODES;
  const width = authored?.width ?? 0;
  const height = authored?.height ?? 0;
  const difference = useMemo(
    () =>
      placeComparisonOverlay(comparison, topology, {
        nodes,
        edges: authored?.comparisonEdges ?? [],
        width,
        height,
      }),
    [comparison, topology, nodes, authored, width, height],
  );
  const fitZoom =
    pane.width === 0
      ? 1
      : Math.max(
          MIN_ZOOM,
          Math.min(
            1,
            (pane.width - FRAME_INSET) / (difference.width + 2 * CANVAS_PADDING),
            (pane.height - FRAME_INSET) / (difference.height + 2 * CANVAS_PADDING),
          ),
        );
  const zoom = manualZoom === "fit" ? fitZoom : (manualZoom ?? fitZoom);
  const setZoom = (value: number) => setManualZoom(Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, value)));
  const fitToPane = () => setManualZoom("fit");

  const designVisible = visible.has("design");
  const simulationVisible = visible.has("simulation");
  const nodeStatuses = new Map(
    entities.constructs.map((entity) => [
      entity.id,
      designVisible ? graphStatus(modelSnapshot, entity.id) : null,
    ]),
  );
  const indicatorsByConstruct = new Map<ConstructId, readonly IndicatorSpec[]>(
    visible.has("measurement")
      ? entities.constructs.map((construct) => [construct.id, construct.indicators])
      : [],
  );

  const simulationResult = simulationVisible ? simulation : null;
  const focus = hovered ?? selection;
  const focused = useMemo(() => (focus ? focusedParts(focus, topology) : null), [focus, topology]);

  return {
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
  };
}
