import type {
  ConstructSpec,
  DynamicalModelSpec,
  DynamicsMechanismSpec,
  IndicatorSpec,
  ParameterId,
  ParameterSpec,
} from "@grassmoth/api-types";
import type { ModelEntities } from "@/lib/model-asset/entities";
import {
  coefficientLine,
  type Equation,
  type EquationToken,
  mechanismEquation,
  readingLine,
} from "@/lib/model-asset/equations";
import { parameterLaw, stateLaw } from "@/lib/model-asset/laws";
import { type EntitySelection, humanize, mechanismName } from "@/lib/model-asset/selection";
import type { SpecPlots } from "@/lib/model-asset/spec-plots";
import { ParameterLawText, Phrases, StateLawText } from "./equation-text";
import { Section } from "./scope-primitives";

interface Formula {
  readonly key: string;
  readonly label: string;
  readonly operator: "=" | "~";
  readonly equation: Equation | null;
  readonly standardized?: boolean;
}

/** Compact inline formula attached directly above the plot it defines. */
export function InlineFormula({
  operator,
  equation,
  standardized = false,
}: {
  readonly operator: "=" | "~";
  readonly equation: Equation | null;
  readonly standardized?: boolean;
}) {
  return (
    <p className="m-0 text-[11px] leading-snug text-foreground/90">
      <span className="font-mono text-muted-foreground">{operator}&nbsp;</span>
      {equation ? (
        <Phrases equation={equation} />
      ) : (
        <span className="text-muted-foreground">? (no likelihood assigned)</span>
      )}
      {standardized && <span className="text-muted-foreground"> · standardized</span>}
    </p>
  );
}

/** Non-plotted construct details: Student-t innovations, unassigned coefficients, or cross-construct terms. */
export function StateExtraFormulas({
  state,
  entities,
}: {
  readonly state: ConstructSpec;
  readonly entities: ModelEntities;
}) {
  const extras = state.coefficients
    .filter((operand) => operand.value === null || operand.construct_ids.length > 0)
    .map((operand): Formula => {
      const { partner, equation } = coefficientLine(entities, operand);
      return {
        key: `${operand.role}/${partner?.id ?? ""}`,
        label: humanize(operand.role) + (partner ? ` with ${humanize(partner.name)}` : ""),
        operator: "=",
        equation,
      };
    });
  if (extras.length === 0 && state.innovation_family !== "student_t") return null;
  return (
    <div className="space-y-1 border-t border-border/50 pt-1.5 text-[11px]">
      {state.innovation_family === "student_t" && (
        <p className="m-0 text-muted-foreground">Student-t innovations</p>
      )}
      {extras.map(({ key, label, operator, equation }) => (
        <p key={key} className="m-0 leading-snug">
          <span className="font-medium text-foreground">{label}</span>
          <span className="font-mono text-muted-foreground"> {operator}&nbsp;</span>
          {equation && <Phrases equation={equation} />}
        </p>
      ))}
    </div>
  );
}

function measurement(entities: ModelEntities, indicator: IndicatorSpec): Formula {
  const { law } = readingLine(entities, indicator);
  return {
    key: indicator.observation.id,
    label: humanize(indicator.observation.name),
    operator: "~",
    equation: law,
    standardized: indicator.likelihood?.standardized === true,
  };
}

function contribution(
  entities: ModelEntities,
  mechanism: DynamicsMechanismSpec,
  effect: ConstructSpec,
): Formula {
  return {
    key: mechanism.id,
    label: `${mechanismName(mechanism.id)} (${effect.temporal_status === "time_varying" ? "drift term" : "term"} for ${humanize(effect.name)})`,
    operator: "=",
    equation: mechanismEquation(entities, mechanism, effect),
  };
}

function formulaParameters(formulas: readonly Formula[]) {
  const parameters = new Map<ParameterId, ParameterSpec>();
  const collect = (tokens: readonly EquationToken[]) => {
    for (const token of tokens) {
      if (token.kind === "parameter") parameters.set(token.parameter.id, token.parameter);
      if (token.kind === "superscript") collect(token.tokens);
    }
  };
  for (const formula of formulas) collect(formula.equation?.flat() ?? []);
  return [...parameters.values()];
}

function constructUnplottedFormulas(
  entities: ModelEntities,
  effect: ConstructSpec,
  hasPlots: boolean,
): Formula[] {
  if (hasPlots) {
    return effect.role === "exogenous"
      ? effect.indicators
          .filter((indicator) => !indicator.likelihood)
          .map((indicator) => measurement(entities, indicator))
      : [];
  }
  const coefficients = effect.coefficients.map((operand): Formula => {
    const { partner, equation } = coefficientLine(entities, operand);
    return {
      key: `${operand.role}/${partner?.id ?? ""}`,
      label: humanize(operand.role) + (partner ? ` with ${humanize(partner.name)}` : ""),
      operator: "=",
      equation,
    };
  });
  return effect.role === "endogenous"
    ? coefficients
    : [...coefficients, ...effect.indicators.map((indicator) => measurement(entities, indicator))];
}

function unplottedFormulas(
  entities: ModelEntities,
  selection: EntitySelection,
  hasPlots: boolean,
): Formula[] {
  if (selection.kind === "indicator") {
    const indicator = entities.indicatorById.get(selection.id);
    if (!indicator) return [];
    return hasPlots && indicator.likelihood ? [] : [measurement(entities, indicator)];
  }
  const edge = selection.kind === "edge" ? entities.edgeById.get(selection.id) : undefined;
  const effect =
    selection.kind === "construct"
      ? entities.constructById.get(selection.id)
      : edge && entities.constructById.get(edge.effect.id);
  if (!effect) return [];
  const hasGlyph = selection.glyph !== undefined;
  if (hasGlyph || edge) {
    if (hasPlots && hasGlyph) return [];
    return (edge?.mechanisms ?? effect.dynamics)
      .filter((m) => !selection.glyph || m.id === selection.glyph)
      .map((m) => contribution(entities, m, effect));
  }
  return constructUnplottedFormulas(entities, effect, hasPlots);
}

/**
 * Fallback equations column shown only when a selected node has no plotted specification
 * (for example an unassigned likelihood, an unplotted model revision, or a bare edge).
 * Plotted nodes show their formulas directly inline on their charts.
 */
export function UnplottedEquations({
  model,
  entities,
  selection,
  plots,
}: {
  readonly model: DynamicalModelSpec;
  readonly entities: ModelEntities;
  readonly selection: EntitySelection;
  readonly plots: SpecPlots | null;
}) {
  const hasPlots = plots !== null;
  const hasGlyph = selection.kind !== "indicator" && selection.glyph !== undefined;
  const state =
    selection.kind === "construct" && !hasGlyph
      ? entities.constructById.get(selection.id)
      : undefined;
  const trajectory = state ? plots?.trajectories.get(state.id) : undefined;
  const law =
    state && (!hasPlots || (state.role === "exogenous" && trajectory?.kind !== "paths"))
      ? stateLaw(model, state)
      : null;
  const formulas = unplottedFormulas(entities, selection, hasPlots);
  const parameters = formulaParameters(formulas);
  if (!law && formulas.length === 0) return null;
  return (
    <Section title="Equations" wide>
      <div className="space-y-1.5">
        {law && state && (
          <div className="leading-relaxed">
            <span className="font-semibold text-foreground">{humanize(state.name)}</span>
            <StateLawText law={law} />
          </div>
        )}
        {formulas.map(({ key, label, operator, equation, standardized }) => (
          <p key={key} className="m-0 leading-relaxed">
            <span className="font-semibold text-foreground">{label}</span>
            <span className="font-mono text-muted-foreground"> {operator}&nbsp;</span>
            {equation ? (
              <Phrases equation={equation} />
            ) : (
              <span className="text-muted-foreground">? (no likelihood assigned)</span>
            )}
            {standardized && <span className="text-muted-foreground"> · standardized</span>}
          </p>
        ))}
      </div>
      {parameters.length > 0 && (
        <div className="space-y-1.5 border-t border-border/55 pt-1.5">
          {parameters.map((parameter) => (
            <p key={parameter.id} className="m-0 leading-relaxed">
              <span className="font-medium text-foreground">{humanize(parameter.name)}</span>{" "}
              <span className="font-mono text-muted-foreground">~&nbsp;</span>
              <span className="font-mono text-[10.5px]">
                <ParameterLawText law={parameterLaw(model, parameter)} />
              </span>
            </p>
          ))}
        </div>
      )}
    </Section>
  );
}
