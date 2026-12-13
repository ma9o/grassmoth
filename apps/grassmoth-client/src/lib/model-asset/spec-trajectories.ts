import type {
  ConstructId,
  ConstructSpec,
  DistributionId,
  DynamicalModelSpec,
  DynamicsMechanismSpec,
  IndicatorSpec,
  JointLawLayout,
} from "@grassmoth/api-types";
import { type CoefficientUse, coefficientUses, modelConstructs } from "@/lib/model-accessors";
import { formatModelDate } from "@/lib/utils/format";
import {
  type ExpressionInputs,
  expressionStates,
  finiteValue,
  mechanismDrift,
  PlotUnavailable,
} from "./expression-evaluation";
import { durationDays, type ModelDraws } from "./model-draws";
import { observationArguments } from "./observation-law";
import { humanize, mechanismName } from "./selection";

const DAY_MS = 86_400_000;

export type StateTrajectory =
  | {
      readonly kind: "paths";
      readonly label: string;
      readonly note: string;
      readonly times: readonly number[];
      readonly timeOrigin: string;
      readonly rows: readonly (readonly number[])[];
      readonly retained: boolean;
    }
  | { readonly kind: "unavailable"; readonly label: string; readonly reason: string };

export type OutputSamples =
  | {
      readonly kind: "samples";
      readonly label: string;
      readonly note: string;
      readonly values: readonly number[];
      readonly retained: boolean;
    }
  | { readonly kind: "unavailable"; readonly label: string; readonly reason: string };

export function median(values: readonly number[]): number {
  if (values.length === 0) throw new PlotUnavailable("No display draws to summarize.");
  const sorted = values.toSorted((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const upper = sorted[middle];
  if (upper === undefined) throw new PlotUnavailable("No display draws to summarize.");
  if (sorted.length % 2 === 1) return upper;
  const lower = sorted[middle - 1];
  if (lower === undefined) throw new PlotUnavailable("No display draws to summarize.");
  return (lower + upper) / 2;
}

export function isRetainedDistribution(
  model: DynamicalModelSpec,
  id: DistributionId | null | undefined,
): boolean {
  return (
    id != null &&
    model.law_layouts[id] !== undefined &&
    model.distributions[id]?.distribution === "MixtureSameFamily"
  );
}

export function usesRetainedLaw(
  model: DynamicalModelSpec,
  uses: readonly CoefficientUse[],
): boolean {
  return uses.some((use) =>
    isRetainedDistribution(model, model.parameters[use.parameterId]?.distribution),
  );
}

/** The model window's final day, on a time axis with the given origin. */
function windowEnd(model: DynamicalModelSpec, origin: string): number {
  const horizon = durationDays(model.time.window.horizon);
  if (origin === "relative") return horizon;
  return (Date.parse(model.time.window.start) - Date.parse(origin)) / DAY_MS + horizon;
}

function shiftedTimes(layout: JointLawLayout, timeOrigin: string): readonly number[] {
  const shift =
    timeOrigin === "relative" || layout.time_origin === "relative"
      ? 0
      : (Date.parse(layout.time_origin) - Date.parse(timeOrigin)) / DAY_MS;
  return layout.time_points.map((point) => point + shift);
}

/**
 * A held path as the line it is: each value runs from its day to the next change, where the
 * line steps and the day appears twice, and the last value runs to `end`.
 */
function heldLine(
  days: readonly number[],
  values: readonly number[],
  end: number,
): { readonly days: readonly number[]; readonly values: readonly number[] } {
  const points = days.flatMap((day, index) => {
    const value = values[index];
    const previous = values[index - 1];
    if (value === undefined) return [];
    return previous === undefined
      ? [[day, value] as const]
      : [[day, previous] as const, [day, value] as const];
  });
  const last = points.at(-1);
  const line = last && end > last[0] ? [...points, [end, last[1]] as const] : points;
  return { days: line.map(([day]) => day), values: line.map(([, value]) => value) };
}

function readingTimeNote(draws: ModelDraws): string {
  const firstTime = draws.times[0];
  if (firstTime === undefined) return "";
  if (draws.timeOrigin === "relative") return `At model day ${firstTime}. `;
  return `At ${formatModelDate(firstTime, draws.timeOrigin)}. `;
}

function mechanismCoordinateNote(
  readIds: readonly ConstructId[],
  model: DynamicalModelSpec,
  retained: boolean,
): string {
  if (readIds.length === 0) return "Constant drift";
  if (readIds.some((id) => !model.constructs[id]?.distribution)) {
    return "Model law at the initial state";
  }
  return retained
    ? "Model law at the saved state coordinates"
    : "Model law at the authored input trajectory";
}

function sampleStateTrajectory(
  constructId: ConstructId,
  times: readonly number[],
  draws: ModelDraws,
  meta: { readonly label: string; readonly note: string; readonly retained: boolean },
): StateTrajectory {
  try {
    return {
      kind: "paths",
      label: meta.label,
      note: meta.note,
      times,
      timeOrigin: draws.timeOrigin,
      retained: meta.retained,
      rows: Array.from({ length: draws.count }, (_, draw) =>
        times.map((time) => finiteValue(draws.inputs(draw, time).state(constructId))),
      ),
    };
  } catch (error) {
    if (!(error instanceof PlotUnavailable)) throw error;
    return { kind: "unavailable", label: meta.label, reason: error.message };
  }
}

/**
 * A known input's authored path over the model window. Each value holds until the next change,
 * and a fixed path collapses to a single line rather than one per draw.
 */
function heldExogenousPath(
  construct: ConstructSpec,
  layout: JointLawLayout,
  model: DynamicalModelSpec,
  draws: ModelDraws,
): StateTrajectory {
  const label = `${humanize(construct.name)}: state law`;
  const note =
    "The authored trajectory law: each value holds until the next point, and the last to the end of the model window.";
  const changes = shiftedTimes(layout, draws.timeOrigin);
  const sampled = sampleStateTrajectory(construct.id, changes, draws, {
    label,
    note,
    retained: false,
  });
  if (sampled.kind === "unavailable") return sampled;
  const end = windowEnd(model, draws.timeOrigin);
  const lines = sampled.rows.map((values) => heldLine(changes, values, end));
  const [first] = lines;
  if (!first) return { kind: "unavailable", label, reason: "No saved trajectory points." };
  const fixed = lines.every((line) =>
    line.values.every((value, index) => value === first.values[index]),
  );
  return {
    ...sampled,
    times: first.days,
    rows: (fixed ? [first] : lines).map((line) => line.values),
    retained: false,
  };
}

function constructTrajectory(
  construct: ConstructSpec,
  model: DynamicalModelSpec,
  draws: ModelDraws,
): StateTrajectory | null {
  const name = humanize(construct.name);
  if (construct.role === "exogenous") {
    const layout = construct.distribution ? model.law_layouts[construct.distribution] : undefined;
    if (layout && layout.time_points.length > 0) {
      return heldExogenousPath(construct, layout, model, draws);
    }
    const time0 = draws.times[0] ?? 0;
    return sampleStateTrajectory(construct.id, [time0], draws, {
      label: `${name}: ${construct.distribution ? "state law" : "initial state law"}`,
      note: construct.distribution
        ? "State draws from the saved model law."
        : "Initial state distribution; later trajectories come from simulate.",
      retained: isRetainedDistribution(model, construct.distribution),
    });
  }
  if (construct.distribution === null) return null;
  const layout = model.law_layouts[construct.distribution];
  const times =
    layout && layout.time_points.length > 0 ? shiftedTimes(layout, draws.timeOrigin) : draws.times;
  return sampleStateTrajectory(construct.id, times, draws, {
    label: `${name}: state law`,
    note: "Posterior state trajectories from the saved joint law.",
    retained: isRetainedDistribution(model, construct.distribution),
  });
}

export function constructTrajectories(
  model: DynamicalModelSpec,
  draws: ModelDraws,
): ReadonlyMap<ConstructId, StateTrajectory> {
  const entries: (readonly [ConstructId, StateTrajectory])[] = [];
  for (const construct of modelConstructs(model)) {
    const trajectory = constructTrajectory(construct, model, draws);
    if (trajectory !== null) entries.push([construct.id, trajectory]);
  }
  return new Map(entries);
}

export function firstDayStateValues(
  constructId: ConstructId,
  draws: ModelDraws,
): readonly number[] {
  const time0 = draws.times[0] ?? 0;
  return Array.from({ length: draws.count }, (_, draw) =>
    finiteValue(draws.inputs(draw, time0).state(constructId)),
  );
}

export function mechanismOutputSamples(
  mechanism: DynamicsMechanismSpec,
  target: ConstructId,
  model: DynamicalModelSpec,
  draws: ModelDraws,
): OutputSamples {
  const targetName = humanize(model.constructs[target]?.name ?? target);
  const label = `${mechanismName(mechanism.id)} into ${targetName}`;
  const expressions = [mechanism.expression];
  const readIds = expressionStates(expressions);
  const retained =
    usesRetainedLaw(model, coefficientUses(expressions)) ||
    readIds.some((id) => isRetainedDistribution(model, model.constructs[id]?.distribution));
  const time0 = draws.times[0] ?? 0;
  try {
    return {
      kind: "samples",
      label,
      note: `${readingTimeNote(draws)}${mechanismCoordinateNote(readIds, model, retained)}; contribution in ${targetName} units per day.`,
      values: Array.from({ length: draws.count }, (_, draw) =>
        finiteValue(mechanismDrift(mechanism, draws.inputs(draw, time0), target)),
      ),
      retained,
    };
  } catch (error) {
    if (!(error instanceof PlotUnavailable)) throw error;
    return { kind: "unavailable", label, reason: error.message };
  }
}

export function expectedReadingSamples(
  indicator: IndicatorSpec,
  model: DynamicalModelSpec,
  draws: ModelDraws,
  expected: (inputs: ExpressionInputs) => number,
): OutputSamples {
  const label = `Expected reading for ${humanize(indicator.observation.name)}`;
  const time0 = draws.times[0] ?? 0;
  const units = indicator.likelihood?.standardized ? "in standardized units" : "in recorded units";
  const expressions = indicator.likelihood
    ? observationArguments(indicator.likelihood.law).map(([, expr]) => expr)
    : [];
  const owner = modelConstructs(model).find((construct) =>
    construct.indicators.some((item) => item.observation.id === indicator.observation.id),
  );
  const retained =
    usesRetainedLaw(model, coefficientUses(expressions)) ||
    expressionStates(expressions).some((id) =>
      isRetainedDistribution(model, model.constructs[id]?.distribution),
    ) ||
    isRetainedDistribution(model, owner?.distribution);
  try {
    return {
      kind: "samples",
      label,
      note: `${readingTimeNote(draws)}Expected reading at the ${retained ? "saved state coordinates" : "initial state"} ${units}.`,
      values: Array.from({ length: draws.count }, (_, draw) =>
        finiteValue(expected(draws.inputs(draw, time0, indicator))),
      ),
      retained,
    };
  } catch (error) {
    if (!(error instanceof PlotUnavailable)) throw error;
    return { kind: "unavailable", label, reason: error.message };
  }
}
