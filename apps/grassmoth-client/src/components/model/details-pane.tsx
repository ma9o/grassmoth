import type { TimelineRevision } from "@grassmoth/api-types";
import { Button } from "@/components/ui/button";
import { type EntityPresentation, resolveEntity } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { humanize, mechanismName } from "@/lib/model-asset/selection";
import { glyphKey, type SpecPlots, viewedSpecPlots } from "@/lib/model-asset/spec-plots";
import { cn } from "@/lib/utils";
import { AuthoredEquations } from "./authored-equations";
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
  plots,
}: {
  readonly selection: EntitySelection | null;
  readonly entity: EntityPresentation | null | undefined;
  readonly context: ScopeContext;
  readonly loading: boolean;
  readonly tick: TimelineRevision | undefined;
  readonly plots: SpecPlots | null;
}) {
  if (loading) {
    return (
      <p role="status" className="text-xs">
        Loading version…
      </p>
    );
  }
  if (context.dataDiff) {
    return (
      <DataComparisonEvidence context={context} report={context.dataDiff} selection={selection} />
    );
  }
  if (!selection) return <ModelScope context={context} tick={tick} />;
  if (!entity) return <Hint>This {selection.kind} is absent from this revision.</Hint>;
  if (selection.glyph) {
    return <FunctionDetails selection={selection} entity={entity} context={context} />;
  }
  if (selection.kind === "construct") {
    const editReadings = plots ? "nodes" : "rows";
    return (
      <ConstructScope
        context={context}
        id={selection.id}
        editReadings={tick?.record.attempt.action === "edit_model" ? editReadings : null}
      />
    );
  }
  if (selection.kind === "edge") return <EdgeScope context={context} id={selection.id} />;
  return (
    <IndicatorScope
      context={context}
      id={selection.id}
      hasSpecPlot={plots?.has(selection.id) === true}
    />
  );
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
  "flex min-h-0 flex-1 flex-row flex-wrap content-start items-start gap-x-3 gap-y-[18px] overflow-x-auto pb-2 [writing-mode:vertical-lr] [&>*]:[writing-mode:horizontal-tb] [&>section]:max-h-full [&>section]:w-[280px] [&>section[data-wide]]:w-[400px] [&>section>div:last-child]:overflow-auto";

/**
 * An edit shows equations with their selected DAG node. Other actions retain model-wide navigation.
 * Clearing selection returns to the model-wide state produced by the viewed action:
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
 *   indicator scopes that evidence to it; selecting a construct scopes it to its indicators.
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
  const plots = viewedSpecPlots(context.modelSnapshot, step);
  const model = context.modelSnapshot.dynamical_model_spec;
  const overview =
    step !== "edit_model" && model && context.entities.constructs.length > 0 ? model : null;
  const related = entity && entity.relationships.length > 0 ? entity : null;
  return (
    <section
      aria-label="Model details"
      className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden rounded-2xl border bg-card"
    >
      <div className="flex min-h-11 flex-none items-center gap-2 border-b px-3 py-1.5 text-xs">
        <h2 className="min-w-0 flex-1 font-semibold">{detailsTitle(selection, entity)}</h2>
        {selection && (
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            aria-label="Show model state"
            onClick={() => context.select(null)}
          >
            ×
          </Button>
        )}
        <PaneToggle title="model state" />
      </div>
      <div className="flex min-h-0 flex-1 gap-3 p-3">
        {overview && (
          <div className="flex min-h-0 min-w-[440px] flex-1 border-r pr-3 pb-2 [&>section]:max-h-full [&>section]:w-full [&>section>div:last-child]:overflow-y-auto">
            <AuthoredEquations model={overview} context={context} selection={selection} />
          </div>
        )}
        <div
          className={cn(
            "flex min-h-0 min-w-0 flex-col gap-2",
            overview ? "max-w-[calc(100%-464px)] flex-none" : "flex-1",
          )}
        >
          {related && <DefinitionContext entity={related} onSelect={context.select} />}
          <div key={selection ? glyphKey(selection) : tick?.record.seq} className={SCOPE}>
            {!loading && step === "edit_model" && model && selection && entity && (
              <NodeEquations
                model={model}
                entities={context.entities}
                selection={selection}
                separateNodes={plots !== null}
              />
            )}
            {!loading && plots && selection && entity && (
              <SpecSections context={context} selection={selection} plots={plots} />
            )}
            <DetailsContent
              selection={selection}
              entity={entity}
              context={context}
              loading={loading}
              tick={tick}
              plots={plots}
            />
          </div>
        </div>
      </div>
    </section>
  );
}
