"use client";

import type { ConstructId, TimelineRevision } from "@grassmoth/api-types";
import { Check, ChevronLeft, ChevronRight, X } from "lucide-react";
import { useEffect, useState } from "react";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { type EntityPresentation, resolveEntity } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { humanize, mechanismName } from "@/lib/model-asset/selection";
import { glyphKey, type SpecPlots, viewedSpecPlots } from "@/lib/model-asset/spec-plots";
import { DefinitionContext } from "./definition-context";
import { UnplottedEquations } from "./node-equations";
import { Hint, Section } from "./scope-primitives";
import { ConstructScope } from "./scopes/construct-scope";
import { DataComparisonEvidence, PreparedObservations } from "./scopes/data-details";
import { EdgeScope } from "./scopes/edge-scope";
import { ModelComparisonDetails } from "./scopes/edit-details";
import { FitDetails } from "./scopes/fit-details";
import { IndicatorScope } from "./scopes/indicator-scope";
import { ModelChecks, PrunedEntities, QuestionDetails } from "./scopes/question-details";
import { Reasoning } from "./scopes/reasoning";
import { inlineSpecSummary, SpecSections } from "./scopes/spec-sections";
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
      <ModelChecks context={context} />
      <PrunedEntities context={context} />
      {!identification && context.entities.constructs.length === 0 && (
        <Hint>No identification report or authored equations available.</Hint>
      )}
    </>
  );
}

function hasSelectedGlyph(selection: EntitySelection | null): boolean {
  return selection !== null && selection.kind !== "indicator" && selection.glyph !== undefined;
}

/** Reasoning for a selected edge mechanism when the edge carries text. */
function FunctionDetails({
  selection,
  context,
}: {
  readonly selection: EntitySelection;
  readonly context: ScopeContext;
}) {
  if (selection.kind !== "edge") return null;
  const edge = context.entities.edgeById.get(selection.id);
  if (!edge || edge.reasoning.text.trim().length === 0) return null;
  return (
    <Section title="Relationship">
      <Reasoning value={edge.reasoning} />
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
  const hasGlyph = hasSelectedGlyph(selection);
  if (context.dataDiff && !hasGlyph) {
    return (
      <DataComparisonEvidence context={context} report={context.dataDiff} selection={selection} />
    );
  }
  if (!selection) return <ModelScope context={context} tick={tick} />;
  if (!entity) return <Hint>This {selection.kind} is absent from this revision.</Hint>;
  if (hasGlyph) return <FunctionDetails selection={selection} context={context} />;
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
  if (selection.kind !== "indicator" && selection.glyph !== undefined) {
    return mechanismName(selection.glyph);
  }
  return owner.label;
}

function ConstructHeaderBadges({
  context,
  constructId,
}: {
  readonly context: ScopeContext;
  readonly constructId: ConstructId;
}) {
  const construct = context.entities.constructById.get(constructId);
  if (!construct) return null;
  const finding = context.modelSnapshot.identification?.treatments[constructId];
  return (
    <>
      <span className="text-[11px] text-muted-foreground">
        {construct.role} · {humanize(construct.temporal_status)}
      </span>
      {finding?.status === "identified" && (
        <Tooltip>
          <TooltipTrigger
            render={
              <span
                tabIndex={0}
                className="inline-flex cursor-default items-center gap-1 rounded-full bg-success/10 px-1.5 py-0.5 text-[10px] font-medium text-success outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />
            }
          >
            <Check className="size-2.5" aria-hidden="true" />
            identified
          </TooltipTrigger>
          <TooltipContent>
            <span className="font-mono text-[10.5px]">Do-calculus · {finding.estimand}</span>
          </TooltipContent>
        </Tooltip>
      )}
      {finding?.status === "not_identified" && (
        <span className="inline-flex items-center gap-1 rounded-full bg-destructive/10 px-1.5 py-0.5 text-[10px] font-medium text-destructive">
          not identified
        </span>
      )}
    </>
  );
}

function DetailsHeader({
  selection,
  entity,
  context,
  plots,
}: {
  readonly selection: EntitySelection | null;
  readonly entity: EntityPresentation | null | undefined;
  readonly context: ScopeContext;
  readonly plots: SpecPlots | null;
}) {
  const hasGlyph = hasSelectedGlyph(selection);
  const ownerLink = entity && selection?.kind === "construct" && hasGlyph ? entity : undefined;
  const showContext =
    entity != null && (entity.relationships.length > 0 || ownerLink !== undefined);
  const specSummary = inlineSpecSummary(plots, selection);
  const selectedConstructId =
    selection?.kind === "construct" && !hasGlyph ? selection.id : undefined;
  return (
    <div className="flex min-h-9 flex-none items-center gap-2 border-b border-border/80 bg-surface-subtle/80 px-3.5 py-1 text-xs">
      <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-0.5">
        <h2 className="truncate text-[12.5px] font-semibold tracking-[-0.01em] text-foreground">
          {detailsTitle(selection, entity)}
        </h2>
        {showContext && (
          <>
            <span aria-hidden="true" className="text-muted-foreground/55">
              ·
            </span>
            <DefinitionContext
              entity={entity}
              {...(ownerLink ? { ownerLink } : {})}
              onSelect={context.select}
            />
          </>
        )}
        {selectedConstructId !== undefined && (
          <>
            <span aria-hidden="true" className="text-muted-foreground/55">
              ·
            </span>
            <ConstructHeaderBadges context={context} constructId={selectedConstructId} />
          </>
        )}
        {specSummary && (
          <>
            <span aria-hidden="true" className="text-muted-foreground/55">
              ·
            </span>
            <span className="font-mono text-[10.5px] text-muted-foreground">{specSummary}</span>
          </>
        )}
      </div>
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
  );
}

/**
 * The scope's sections flow down the pane, then across it. The box itself flows vertically and
 * its sections flow back: only then is it as wide as the columns it holds, where a wrapping
 * column flexbox keeps the width of one. The equations take the width that leaves.
 */
const SCOPE =
  "workbench-scroll flex min-h-0 flex-1 flex-row flex-wrap content-start items-start gap-x-5 gap-y-3 overflow-x-auto pb-1.5 [writing-mode:vertical-lr] [&>*]:[writing-mode:horizontal-tb] [&>section]:max-h-full [&>section]:w-[234px] [&>section[data-wide]]:w-[306px] [&>section>div:last-child]:overflow-auto";

function ScopeLegendBar({
  hasDataDiff,
  hasSelection,
}: {
  readonly hasDataDiff: boolean;
  readonly hasSelection: boolean;
}) {
  if (hasSelection || !hasDataDiff) return null;
  return (
    <div className="flex flex-none flex-wrap items-center gap-x-3 gap-y-1 border-b border-border/50 pb-1.5 text-[10.5px] text-muted-foreground">
      <span className="inline-flex items-center gap-1.5">
        <span
          aria-hidden="true"
          className="size-2 rounded-full"
          style={{ background: cssColor(CHART_COLORS.observed) }}
        />
        Observed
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
        <span style={{ color: cssColor(CHART_COLORS.added) }}>added</span>
        <span style={{ color: cssColor(CHART_COLORS.removed) }}>removed</span>
        <span style={{ color: cssColor(CHART_COLORS.revised) }}>revised</span>
      </span>
    </div>
  );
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
 *   selecting a mechanism node inspects its equation and specification plots.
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
  const hasGlyph = hasSelectedGlyph(selection);
  const showSpec =
    !loading &&
    plots !== null &&
    selection !== null &&
    entity !== null &&
    (!context.dataDiff || hasGlyph);
  const actionFirst =
    (step === "prepare_data" || step === "simulate") && selection !== null && !hasGlyph;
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
      <DetailsHeader selection={selection} entity={entity} context={context} plots={plots} />
      <div className="relative flex min-h-0 min-w-0 flex-1 flex-col gap-2 bg-card p-2.5">
        <ScopeLegendBar hasDataDiff={context.dataDiff !== null} hasSelection={selection !== null} />
        <div className="relative flex min-h-0 min-w-0 flex-1">
          <div ref={setScopeRef} key={scopeKey} className={SCOPE}>
            {!loading && model && selection && entity && (
              <UnplottedEquations
                model={model}
                entities={context.entities}
                selection={selection}
                plots={showSpec ? plots : null}
              />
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
            <div className="pointer-events-none absolute inset-y-0 left-0 flex w-9 items-center justify-start bg-gradient-to-r from-card via-card/80 to-transparent pl-0.5">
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
            <div className="pointer-events-none absolute inset-y-0 right-0 flex w-9 items-center justify-end bg-gradient-to-l from-card via-card/80 to-transparent pr-0.5">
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
