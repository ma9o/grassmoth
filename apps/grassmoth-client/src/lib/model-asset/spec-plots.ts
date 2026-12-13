import type {
  ConstructId,
  ConstructSpec,
  DynamicalModelSpec,
  DynamicsMechanismSpec,
  Expression,
  IndicatorSpec,
  ModelSnapshot,
} from "@grassmoth/api-types";
import {
  type CoefficientUse,
  coefficientUses,
  modelConstructs,
  modelEdges,
} from "@/lib/model-accessors";
import {
  type ExpressionInputs,
  type ExpressionValue,
  expressionStates,
  finiteValue,
  mechanismDrift,
  PlotUnavailable,
} from "./expression-evaluation";
import { type ModelDraws, modelDraws } from "./model-draws";
import { type EntitySelection, humanize, mechanismName } from "./selection";
import { readingArguments, readingLawPlot } from "./spec-reading-law";
import {
  type LawPoint,
  type PlotResult,
  plotGrid,
  projectPlot,
  type Range,
  type SpecLawPlot,
  stateLawPlot,
} from "./spec-state-law";
import {
  constructTrajectories,
  expectedReadingSamples,
  firstDayStateValues,
  isRetainedDistribution,
  mechanismOutputSamples,
  median,
  type OutputSamples,
  type StateTrajectory,
  usesRetainedLaw,
} from "./spec-trajectories";
import { NUMERIC_SCALE, type ValueScale } from "./value-scale";

export interface ResponseAxis {
  readonly id: ConstructId;
  readonly label: string;
  readonly domain: Range;
  readonly law: SpecLawPlot | null;
  readonly given: readonly number[];
}

export interface ResponseSlice {
  readonly input: ConstructId | null;
  readonly plot: PlotResult<{
    readonly axis: ResponseAxis | null;
    readonly points: readonly LawPoint[];
  }>;
}

interface GlyphOwner {
  readonly selection: EntitySelection;
  readonly construct: ConstructId;
  readonly label: string;
  readonly uses: readonly CoefficientUse[];
  readonly output: OutputSamples | undefined;
  readonly retained: boolean;
}

export type SpecGlyph = GlyphOwner &
  (
    | { readonly kind: "distribution"; readonly law: SpecLawPlot }
    | {
        readonly kind: "response";
        readonly slices: readonly ResponseSlice[];
        readonly units: string;
        readonly outputScale: ValueScale;
      }
  );

export function glyphKey(selection: EntitySelection): string {
  return selection.kind !== "indicator" && selection.glyph !== undefined
    ? `${selection.id}/${selection.glyph}`
    : selection.id;
}

export interface SpecPlots {
  readonly glyphs: ReadonlyMap<string, SpecGlyph>;
  readonly trajectories: ReadonlyMap<ConstructId, StateTrajectory>;
}

/** Both laws belong to the state card. Each dynamics mechanism has its own node. */
export function stateLawGlyphs(plots: SpecPlots, id: ConstructId) {
  return [plots.glyphs.get(`${id}/initial`), plots.glyphs.get(`${id}/noise`)].filter(
    (glyph) => glyph?.kind === "distribution",
  );
}

function isTrivialResponse(
  glyph: Extract<SpecGlyph, { readonly kind: "response" }>,
  distUnavailable: boolean,
): boolean {
  if (distUnavailable && glyph.slices.every((s) => s.plot.kind === "unavailable")) return true;
  if (glyph.uses.length > 0 || glyph.slices.length !== 1) return false;
  const slice = glyph.slices[0];
  if (slice?.plot.kind !== "plot") return false;
  const { points } = slice.plot.value;
  if (points.length === 1) return true;
  return (
    points.length >= 2 && points.every((p) => Math.abs(p.value - p.x) <= 1e-9 && p.min === p.max)
  );
}

export function plotsForSelection(plots: SpecPlots, selection: EntitySelection) {
  if (selection.kind === "indicator") {
    const dist = plots.glyphs.get(selection.id);
    const distUnavailable = dist?.kind === "distribution" && dist.law.shape.kind === "unavailable";
    const response = plots.glyphs.get(`${selection.id}/response`);
    return [
      ...(dist ? [dist] : []),
      ...(response?.kind === "response" && !isTrivialResponse(response, distUnavailable)
        ? [response]
        : []),
    ];
  }
  if (selection.kind === "construct" && selection.glyph === undefined) {
    return stateLawGlyphs(plots, selection.id);
  }
  const exact = plots.glyphs.get(glyphKey(selection));
  if (exact) return [exact];
  return [...plots.glyphs.values()].filter((glyph) => glyph.selection.id === selection.id);
}

/** A sweep changes only the abscissa. Resolve each coefficient coordinate once per draw. */
function sweepInputs(inputs: ExpressionInputs): ExpressionInputs {
  const parameters = new Map<string, ExpressionValue>();
  return {
    state: inputs.state,
    parameter: (id, role) => {
      const key = `${id}/${role ?? ""}`;
      const cached = parameters.get(key);
      if (cached !== undefined) return cached;
      const value = inputs.parameter(id, role);
      parameters.set(key, value);
      return value;
    },
  };
}

function evaluateAtPoint(
  axis: ResponseAxis | null,
  x: number,
  inputs: ExpressionInputs,
  evaluate: (inputs: ExpressionInputs) => number,
): number {
  return finiteValue(
    evaluate(
      axis
        ? {
            parameter: inputs.parameter,
            state: (id) => (id === axis.id ? x : inputs.state(id)),
          }
        : inputs,
    ),
  );
}

/** A median-parameter reference and the outside of all the aligned display curves. */
function responsePoints(
  axis: ResponseAxis | null,
  reference: ExpressionInputs,
  draws: readonly ExpressionInputs[],
  evaluate: (inputs: ExpressionInputs) => number,
): LawPoint[] {
  return (axis ? plotGrid(axis.domain, 64) : [0]).map((x) => {
    const value = evaluateAtPoint(axis, x, reference, evaluate);
    const heights =
      draws.length > 0
        ? draws.map((inputs) => evaluateAtPoint(axis, x, inputs, evaluate))
        : [value];
    return { x, value, min: Math.min(...heights), max: Math.max(...heights) };
  });
}

/** Median and outer envelope across all aligned posterior display curves. */
function responsePointsFromDraws(
  axis: ResponseAxis | null,
  draws: readonly ExpressionInputs[],
  evaluate: (inputs: ExpressionInputs) => number,
): LawPoint[] {
  return (axis ? plotGrid(axis.domain, 64) : [0]).map((x) => {
    const heights = draws.map((inputs) => evaluateAtPoint(axis, x, inputs, evaluate));
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const height of heights) {
      if (height < min) min = height;
      if (height > max) max = height;
    }
    return { x, value: median(heights), min, max };
  });
}

function trajectoryRange(rows: readonly (readonly number[])[]): Range {
  let low = Number.POSITIVE_INFINITY;
  let high = Number.NEGATIVE_INFINITY;
  for (const row of rows) {
    for (const value of row) {
      if (value < low) low = value;
      if (value > high) high = value;
    }
  }
  if (low > high) throw new PlotUnavailable("No saved state trajectory values.");
  return [low, high];
}

interface AxisContext {
  readonly model: DynamicalModelSpec;
  readonly initial: ReadonlyMap<ConstructId, SpecLawPlot>;
  readonly trajectories: ReadonlyMap<ConstructId, StateTrajectory>;
  readonly draws: ModelDraws;
}

function inputAxis(id: ConstructId, context: AxisContext): ResponseAxis {
  const label = humanize(context.model.constructs[id]?.name ?? id);
  const trajectory = context.trajectories.get(id);
  if (trajectory?.kind === "paths" && trajectory.retained) {
    return { id, label, domain: trajectoryRange(trajectory.rows), law: null, given: [] };
  }
  const law = context.initial.get(id);
  if (law) {
    if (law.shape.kind === "unavailable") throw new PlotUnavailable(law.shape.reason);
    return { id, label, domain: law.shape.value.domain, law, given: [] };
  }
  if (trajectory?.kind === "paths") {
    const firstDay = projectPlot(() => firstDayStateValues(id, context.draws));
    return {
      id,
      label,
      domain: trajectoryRange(trajectory.rows),
      law: null,
      given: firstDay.kind === "plot" ? [...new Set(firstDay.value)] : [],
    };
  }
  throw new PlotUnavailable(trajectory?.reason ?? "No schedule assigned.");
}

function readingUnits(indicator: IndicatorSpec): string {
  if ("levels" in indicator.observation.measurement) return "Expected level index";
  return indicator.likelihood?.standardized
    ? "Expected reading (standardized)"
    : "Expected reading";
}

function usesRetainedInputs(
  model: DynamicalModelSpec,
  expressions: readonly Expression[],
): boolean {
  return (
    usesRetainedLaw(model, coefficientUses(expressions)) ||
    expressionStates(expressions).some((id) =>
      isRetainedDistribution(model, model.constructs[id]?.distribution),
    )
  );
}

function buildSlices(
  context: AxisContext,
  expressions: readonly Expression[],
  evaluate: (inputs: ExpressionInputs) => number,
  options: { readonly retained: boolean; readonly indicator?: IndicatorSpec },
): ResponseSlice[] {
  const ids = expressionStates(expressions);
  const time0 = context.draws.times[0] ?? 0;
  if (options.retained) {
    const inputs = Array.from({ length: context.draws.count }, (_, i) =>
      sweepInputs(context.draws.inputs(i, time0, options.indicator)),
    );
    return (ids.length > 0 ? ids : [null]).map((input) => ({
      input,
      plot: projectPlot(() => {
        const axis = input === null ? null : inputAxis(input, context);
        return { axis, points: responsePointsFromDraws(axis, inputs, evaluate) };
      }),
    }));
  }
  const variable = coefficientUses(expressions).length > 0 || ids.length > 1;
  const reference = sweepInputs(context.draws.inputs("median", time0, options.indicator));
  const inputs = Array.from({ length: variable ? context.draws.count : 0 }, (_, i) =>
    sweepInputs(context.draws.inputs(i, time0, options.indicator)),
  );
  return (ids.length > 0 ? ids : [null]).map((input) => ({
    input,
    plot: projectPlot(() => {
      const axis = input === null ? null : inputAxis(input, context);
      return { axis, points: responsePoints(axis, reference, inputs, evaluate) };
    }),
  }));
}

function stateGlyphs(model: DynamicalModelSpec, draws: ModelDraws) {
  const states = new Map<string, SpecGlyph>();
  const initial = new Map<ConstructId, SpecLawPlot>();
  for (const construct of modelConstructs(model).filter((c) => c.role === "endogenous")) {
    const kinds =
      construct.temporal_status === "time_varying"
        ? (["initial", "noise"] as const)
        : (["initial"] as const);
    for (const kind of kinds) {
      const law = stateLawPlot(construct, kind, model, draws);
      if (kind === "initial") initial.set(construct.id, law);
      states.set(`${construct.id}/${kind}`, {
        selection: { kind: "construct", id: construct.id },
        construct: construct.id,
        label: law.label,
        kind: "distribution",
        law,
        uses: law.uses,
        output: undefined,
        retained: law.retained,
      });
    }
  }

  return { states, initial };
}

const cache = new WeakMap<DynamicalModelSpec, SpecPlots>();

/** Conditional laws, response curves, and state trajectories for a saved model. */
export function modelSpecPlots(model: DynamicalModelSpec): SpecPlots {
  const cached = cache.get(model);
  if (cached) return cached;
  const draws = modelDraws(model);
  const trajectories = constructTrajectories(model, draws);
  const constructs = modelConstructs(model);
  const { states: glyphs, initial } = stateGlyphs(model, draws);
  const context: AxisContext = { model, initial, trajectories, draws };
  const add = (glyph: SpecGlyph) => glyphs.set(glyphKey(glyph.selection), glyph);
  const term = (
    mechanism: DynamicsMechanismSpec,
    target: ConstructId,
    owner: Extract<EntitySelection, { kind: "construct" | "edge" }>,
  ) => {
    const expressions = [mechanism.expression];
    const retained = usesRetainedInputs(model, expressions);
    add({
      kind: "response",
      selection: { ...owner, glyph: mechanism.id },
      construct: target,
      label: mechanismName(mechanism.id),
      units: `${humanize(model.constructs[target]?.name ?? target)} per day`,
      outputScale: NUMERIC_SCALE,
      uses: coefficientUses(expressions),
      output: mechanismOutputSamples(mechanism, target, model, draws),
      retained,
      slices: buildSlices(
        context,
        expressions,
        (inputs) => mechanismDrift(mechanism, inputs, target),
        { retained },
      ),
    });
  };
  const reading = (indicator: IndicatorSpec, construct: ConstructSpec) => {
    const { observation } = indicator;
    const args = readingArguments(indicator);
    const law = readingLawPlot(indicator, model, draws, args);
    const responseRetained =
      usesRetainedInputs(model, args.response) ||
      (indicator.likelihood?.law.distribution === "StudentT" &&
        usesRetainedInputs(model, [indicator.likelihood.law.df]));
    add({
      kind: "distribution",
      selection: { kind: "indicator", id: observation.id },
      construct: construct.id,
      label: humanize(observation.name),
      law,
      uses: law.uses,
      output: undefined,
      retained: law.retained,
    });
    glyphs.set(`${observation.id}/response`, {
      kind: "response",
      selection: { kind: "indicator", id: observation.id },
      construct: construct.id,
      label: humanize(observation.name),
      uses: coefficientUses(args.response),
      output: expectedReadingSamples(indicator, model, draws, args.expected),
      retained: responseRetained,
      units: readingUnits(indicator),
      outputScale: law.scale,
      slices: buildSlices(context, args.response, args.expected, {
        retained: responseRetained,
        indicator,
      }),
    });
  };
  for (const construct of constructs) {
    for (const mechanism of construct.dynamics) {
      term(mechanism, construct.id, { kind: "construct", id: construct.id });
    }
    if (construct.role === "endogenous") {
      for (const indicator of construct.indicators) reading(indicator, construct);
    }
  }
  for (const edge of modelEdges(model)) {
    for (const mechanism of edge.mechanisms) {
      term(mechanism, edge.effect.id, { kind: "edge", id: edge.id });
    }
  }
  const result: SpecPlots = { glyphs, trajectories };
  cache.set(model, result);
  return result;
}

export function viewedSpecPlots(snapshot: ModelSnapshot): SpecPlots | null {
  return snapshot.dynamical_model_spec ? modelSpecPlots(snapshot.dynamical_model_spec) : null;
}
