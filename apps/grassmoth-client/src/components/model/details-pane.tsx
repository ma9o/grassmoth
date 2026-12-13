"use client";

import type { TimelineRevision } from "@grassmoth/api-types";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import { useEffect, useState } from "react";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { Button } from "@/components/ui/button";
import { type EntityPresentation, resolveEntity } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { humanize, mechanismName } from "@/lib/model-asset/selection";
import { glyphKey, viewedSpecPlots } from "@/lib/model-asset/spec-plots";
import { DefinitionContext } from "./definition-context";
import { NodeEquations } from "./node-equations";
import { Hint, OwnerLink, Section } from "./scope-primitives";
import { ConstructScope, IdentificationFinding } from "./scopes/construct-scope";
import { DataComparisonEvidence, PreparedObservations } from "./scopes/data-details";
import { EdgeScope } from "./scopes/edge-scope";
import { ModelComparisonDetails } from "./scopes/edit-details";
import { FitDetails } from "./scopes/fit-details";
import { IndicatorScope } from "./scopes/indicator-scope";
import {
  PrunedEntities,
  QuestionChecks,
  QuestionDetails,
  SpecificationChecks,
} from "./scopes/question-details";
import { Reasoning } from "./scopes/reasoning";
import { SpecSections } from "./scopes/spec-sections";
import { SimulationEvidence } from "./simulation-evidence";
import { PaneToggle } from "./workbench-panes";

function ModelScope({
  context,
  tick,
}: {
  readonly context: ScopeContext;
  readonly tick: TimelineRevision | undefined;
}) {
  if (tick?.record.attempt.outcome.status !== "applied" || tick.record.attempt.request === null) {
    return <Hint>No new model-wide state was produced.</Hint>;
  }
  if (tick.record.attempt.action === "fit") return <FitDetails context={context} />;
  if (tick.record.attempt.action === "simulate") return <SimulationEvidence context={context} />;
  if (tick.record.attempt.action === "prepare_data") {
    return <PreparedObservations context={context} />;
  }
  if (tick.record.attempt.action === "data_diff") {
    return context.dataDiff ? (
      <DataComparisonEvidence context={context} report={context.dataDiff} selection={null} />
    ) : (
      <Hint>Reading the saved comparison…</Hint>
    );
  }
  if (tick.record.attempt.action === "model_diff") {
    return <ModelComparisonDetails context={context} />;
  }
  const identification = context.modelSnapshot.identification;

  return (
    <>
      {context.modelSnapshot.dynamical_model_spec && (
        <QuestionDetails context={context} model={context.modelSnapshot.dynamical_model_spec} />
      )}
      <QuestionChecks context={context} />
      <SpecificationChecks context={context} />
      <PrunedEntities context={context} />
      {identification && (
        <Section title="Identification" wide>
          {Object.keys(identification.treatments).length === 0 && (
            <Hint>No treatment findings recorded.</Hint>
          )}
          {context.entities.constructs
            .filter((construct) => construct.id === identification.outcome)
            .map((construct) => (
              <Hint key={construct.id}>Outcome: {humanize(construct.name)}</Hint>
            ))}
          {context.entities.constructs.flatMap((construct) => {
            const finding = identification.treatments[construct.id];
            return finding
              ? [
                  <details key={construct.id}>
                    <summary className="cursor-pointer">
                      <span className="font-medium">{humanize(construct.name)}</span>
                      {" · "}
                      <span className="text-muted-foreground">{humanize(finding.status)}</span>
                    </summary>
                    <div className="mt-1 space-y-1.5 pl-4">
                      <IdentificationFinding context={context} construct={construct} />
                      <Hint>
                        <OwnerLink
                          onClick={() => context.select({ kind: "construct", id: construct.id })}
                        >
                          Inspect {humanize(construct.name)}
                        </OwnerLink>
                      </Hint>
                    </div>
                  </details>,
                ]
              : [];
          })}
        </Section>
      )}
      {!identification && context.entities.constructs.length === 0 && (
        <Hint>No identification report or authored equations available.</Hint>
      )}
    </>
  );
}

/** Links and reasoning for the selected mechanism or reading function. */
function FunctionDetails({
  selection,
  entity,
  context,
}: {
  readonly selection: EntitySelection;
  readonly entity: EntityPresentation;
  readonly context: ScopeContext;
}) {
  if (selection.kind === "edge") {
    const edge = context.entities.edgeById.get(selection.id);
    return (
      edge && (
        <Section title="Relationship">
          <Reasoning value={edge.reasoning} />
        </Section>
      )
    );
  }
  return (
    <Section title={selection.kind === "indicator" ? "Measurement" : "Defined on"}>
      <OwnerLink onClick={() => context.select(entity.selection)}>{entity.label}</OwnerLink>
    </Section>
  );
}

/** A data comparison, the selected part's scope, or the model-wide state with no selection. */
function DetailsContent({
  selection,
  entity,
  context,
  loading,
  tick,
}: {
  readonly selection: EntitySelection | null;
  readonly entity: EntityPresentation | null | undefined;
  readonly context: ScopeContext;
  readonly loading: boolean;
  readonly tick: TimelineRevision | undefined;
}) {
  if (loading) {
    return (
      <p role="status" className="text-xs">
        Loading version…
      </p>
    );
  }
  if (context.dataDiff && !selection?.glyph) {
    return (
      <DataComparisonEvidence context={context} report={context.dataDiff} selection={selection} />
    );
  }
  if (!selection) return <ModelScope context={context} tick={tick} />;
  if (!entity) return <Hint>This {selection.kind} is absent from this revision.</Hint>;
  if (selection.glyph) {
    return <FunctionDetails selection={selection} entity={entity} context={context} />;
  }
  if (selection.kind === "construct") return <ConstructScope context={context} id={selection.id} />;
  if (selection.kind === "edge") return <EdgeScope context={context} id={selection.id} />;
  return <IndicatorScope context={context} id={selection.id} />;
}

function detailsTitle(
  selection: EntitySelection | null,
  owner: EntityPresentation | null | undefined,
) {
  if (!selection) return "Model state";
  if (!owner) return "Absent entity";
  if (selection.glyph === "response") return `Expected reading for ${owner.label}`;
  return selection.glyph ? mechanismName(selection.glyph) : owner.label;
}

/**
 * The scope's sections flow down the pane, then across it. The box itself flows vertically and
 * its sections flow back: only then is it as wide as the columns it holds, where a wrapping
 * column flexbox keeps the width of one. The equations take the width that leaves.
 */
const SCOPE =
  "workbench-scroll flex min-h-0 flex-1 flex-row flex-wrap content-start items-start gap-x-2.5 gap-y-3 overflow-x-auto pb-1.5 [writing-mode:vertical-lr] [&>*]:[writing-mode:horizontal-tb] [&>section]:max-h-full [&>section]:w-[260px] [&>section[data-wide]]:w-[356px] [&>section>div:last-child]:overflow-auto";

function ScopeLegendBar({
  step,
  hasDataDiff,
  hasSelection,
}: {
  readonly step: string | null;
  readonly hasDataDiff: boolean;
  readonly hasSelection: boolean;
}) {
  if (hasSelection) return null;
  if (hasDataDiff) {
    return (
      <div className="flex flex-none flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-border/70 bg-card/85 px-2.5 py-1 text-[10.5px] text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <span
            aria-hidden="true"
            className="size-2 rounded-full"
            style={{ background: cssColor(CHART_COLORS.observed) }}
          />
          Observations sit above replicates
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            aria-hidden="true"
            className="h-0.5 w-3 rounded-full"
            style={{ background: cssColor(CHART_COLORS.replicate) }}
          />
          Replicates
        </span>
        <span className="inline-flex items-center gap-2">
          <span>Changed points:</span>
          <span style={{ color: cssColor(CHART_COLORS.added) }}>added</span>
          <span style={{ color: cssColor(CHART_COLORS.removed) }}>removed</span>
          <span style={{ color: cssColor(CHART_COLORS.revised) }}>revised</span>
        </span>
      </div>
    );
  }
  if (step === "prepare_data") {
    return (
      <p className="m-0 flex-none rounded-md border border-border/70 bg-card/85 px-2.5 py-1 text-[10.5px] text-muted-foreground">
        Every prepared observation at its actual time. Horizontal marks show measurement windows,
        not persistence between observations.
      </p>
    );
  }
  return null;
}

function useHorizontalOverflow() {
  const [element, setElement] = useState<HTMLDivElement | null>(null);
  const [edges, setEdges] = useState({ left: false, right: false });
  useEffect(() => {
    if (!element) return;
    const update = () => {
      const left = element.scrollLeft > 4;
      const right = element.scrollLeft + element.clientWidth < element.scrollWidth - 4;
      setEdges((prev) => (prev.left === left && prev.right === right ? prev : { left, right }));
    };
    update();
    element.addEventListener("scroll", update, { passive: true });
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => {
      element.removeEventListener("scroll", update);
      observer.disconnect();
    };
  }, [element]);
  const nudge = (delta: number) => {
    element?.scrollBy({ left: delta, behavior: "smooth" });
  };
  return [setElement, edges, nudge] as const;
}

/**
 * Selecting any DAG node shows its local equations, specification plots, and entity details across
 * every action. Clearing selection returns to the model-wide state produced by the viewed action:
 * - edit_model: the model as specified, meaning its checks against the question, how the question
 *   is identified, and the evidence of its predictive checks for every indicator under the laws
 *   the model holds.
 * - prepare_data: the panel as a whole, meaning every variable's observations over time and the
 *   dataset-level issues.
 * - fit: the fitted model as a whole, meaning predictive calibration, latent mixing and the
 *   joint posterior. Predictive comparisons of saved observations belong to data_diff.
 * - simulate: the simulation as a whole, meaning its design, the paired draws of every state and
 *   indicator, the effect's paired draws or why it is withheld, and its checks.
 * - data_diff: every variable's observations and all replicates, test-statistic distributions,
 *   each side's statistic histograms, point changes and comparison limitations. Selecting an
 *   indicator scopes that evidence to it; selecting a construct scopes it to its indicators;
 *   selecting a mechanism or expected-reading node inspects its equation and specification plots.
 * - model_diff: structural and law differences between the compared revisions.
 * Evidence stays at full resolution: distributions, individual draws and chains, observations
 * over time. Counts, means, intervals and verdicts may label a chart but never replace it, because
 * reading a Bayesian model depends on seeing the whole distribution.
 */
export function DetailsPane({
  selection,
  context,
  loading,
  tick,
}: {
  readonly selection: EntitySelection | null;
  readonly context: ScopeContext;
  readonly loading: boolean;
  readonly tick: TimelineRevision | undefined;
}) {
  const entity = selection ? resolveEntity(context.entities, selection) : null;
  const step = tick?.record.attempt.action ?? null;
  const plots = viewedSpecPlots(context.modelSnapshot);
  const model = context.modelSnapshot.dynamical_model_spec;
  const related = entity && entity.relationships.length > 0 ? entity : null;
  const showSpec =
    !loading &&
    plots !== null &&
    selection !== null &&
    entity !== null &&
    (!context.dataDiff || Boolean(selection.glyph));
  const actionFirst =
    (step === "prepare_data" || step === "simulate") && selection !== null && !selection.glyph;
  const specSections = showSpec ? (
    <SpecSections context={context} selection={selection} plots={plots} />
  ) : null;
  const scopeKey = selection ? glyphKey(selection) : tick?.record.seq;
  const [setScopeRef, edges, nudge] = useHorizontalOverflow();
  return (
    <section
      aria-label="Model details"
      className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-xl border border-border/90 bg-card shadow-[0_1px_2px_rgba(15,23,42,0.04)]"
    >
      <div className="flex min-h-10 flex-none items-center gap-2 border-b border-border/80 bg-surface-subtle/80 px-3.5 py-1 text-xs">
        <h2 className="min-w-0 flex-1 truncate text-[12.5px] font-semibold tracking-[-0.01em] text-foreground">
          {detailsTitle(selection, entity)}
        </h2>
        {selection && (
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            aria-label="Show model state"
            onClick={() => context.select(null)}
            className="text-muted-foreground hover:text-foreground"
          >
            <X className="size-3.5" aria-hidden="true" />
          </Button>
        )}
        <PaneToggle title="model state" />
      </div>
      <div className="relative flex min-h-0 min-w-0 flex-1 flex-col gap-2 bg-surface-subtle/45 p-2.5">
        {related && <DefinitionContext entity={related} onSelect={context.select} />}
        <ScopeLegendBar
          step={step}
          hasDataDiff={context.dataDiff !== null}
          hasSelection={selection !== null}
        />
        <div className="relative flex min-h-0 min-w-0 flex-1">
          <div ref={setScopeRef} key={scopeKey} className={SCOPE}>
            {!loading && model && selection && entity && (
              <NodeEquations model={model} entities={context.entities} selection={selection} />
            )}
            {!actionFirst && specSections}
            <DetailsContent
              selection={selection}
              entity={entity}
              context={context}
              loading={loading}
              tick={tick}
            />
            {actionFirst && specSections}
          </div>
          {edges.left && (
            <div className="pointer-events-none absolute inset-y-0 left-0 flex w-9 items-center justify-start bg-gradient-to-r from-surface-subtle via-surface-subtle/75 to-transparent pl-0.5">
              <button
                type="button"
                aria-label="Scroll details left"
                onClick={() => nudge(-340)}
                className="pointer-events-auto flex size-6 cursor-pointer items-center justify-center rounded-full border border-border/90 bg-card/95 text-muted-foreground shadow-xs transition-colors hover:text-foreground"
              >
                <ChevronLeft className="size-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
          {edges.right && (
            <div className="pointer-events-none absolute inset-y-0 right-0 flex w-9 items-center justify-end bg-gradient-to-l from-surface-subtle via-surface-subtle/75 to-transparent pr-0.5">
              <button
                type="button"
                aria-label="Scroll details right"
                onClick={() => nudge(340)}
                className="pointer-events-auto flex size-6 cursor-pointer items-center justify-center rounded-full border border-border/90 bg-card/95 text-muted-foreground shadow-xs transition-colors hover:text-foreground"
              >
                <ChevronRight className="size-3.5" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
