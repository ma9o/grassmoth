import type { SimulationReport } from "@grassmoth/api-types";
import { Check, CircleDashed } from "lucide-react";
import { type ModelEntities, resolveEntity } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { type EntitySelection, formatPlain, humanize } from "@/lib/model-asset/selection";
import { DEFAULT_SIMULATION_VIEW } from "@/lib/model-asset/simulation-view";
import { causalEffect } from "@/lib/simulation-report";
import { formatModelDate } from "@/lib/utils/format";
import { Hint, KeyValue, OwnerLink, Section, StatusIcon } from "./scope-primitives";
import { SimulationHistory } from "./scopes/recorded-history";
import { selectionOf } from "./simulation-controls";

type SimulationFinding = SimulationReport["findings"][number];

const findingKey = (finding: SimulationFinding) =>
  `${finding.code}-${typeof finding.subject.target === "string" ? finding.subject.target : finding.subject.target.id}`;

function targetSelection(
  target: SimulationFinding["subject"]["target"],
  entities: ModelEntities,
): EntitySelection | null {
  if (typeof target === "string") return null;
  if (target.kind === "construct") return { kind: "construct", id: target.id };
  if (target.kind === "indicator") return { kind: "indicator", id: target.id };
  if (target.kind === "edge") return { kind: "edge", id: target.id };
  const ownerEdge = entities.edges.find((edge) =>
    edge.mechanisms.some((mechanism) => mechanism.id === target.id),
  );
  if (ownerEdge) return { kind: "edge", id: ownerEdge.id, glyph: target.id };
  const ownerConstruct = entities.constructs.find((construct) =>
    construct.dynamics.some((mechanism) => mechanism.id === target.id),
  );
  return ownerConstruct ? { kind: "construct", id: ownerConstruct.id, glyph: target.id } : null;
}

function entityNameMap(entities: ModelEntities): ReadonlyMap<string, string> {
  return new Map<string, string>([
    ...[...entities.constructs, ...entities.indicators].map((entity): [string, string] => [
      "observation" in entity ? entity.observation.id : entity.id,
      "observation" in entity ? entity.observation.name : entity.name,
    ]),
    ...entities.edges.flatMap((edge): [string, string][] => {
      const entity = resolveEntity(entities, { kind: "edge", id: edge.id });
      return entity ? [[edge.id, entity.label]] : [];
    }),
  ]);
}

function FindingItem({
  finding,
  entities,
  names,
  onSelect,
  showTarget,
}: {
  readonly finding: SimulationFinding;
  readonly entities: ModelEntities;
  readonly names: ReadonlyMap<string, string>;
  readonly onSelect: (selection: EntitySelection) => void;
  readonly showTarget: boolean;
}) {
  const target = finding.subject.target;
  const targetId = typeof target === "string" ? target : target.id;
  const selection = targetSelection(target, entities);
  const failed = finding.kind === "evaluated" && finding.outcome === "failed";
  const measured =
    finding.kind === "evaluated"
      ? finding.evidence.map((item) => item.display_value || item.value.toLocaleString()).join("; ")
      : null;
  const band =
    finding.kind === "evaluated"
      ? finding.evidence.map((item) => item.band_label).join("; ")
      : humanize(finding.reason);
  const note =
    finding.kind === "evaluated"
      ? finding.evidence.map((item) => item.note).join("; ")
      : finding.detail;
  const label = humanize(names.get(targetId) ?? targetId);
  return (
    <div className="space-y-0.5 border-b border-border/50 pb-2 text-[11px] last:border-b-0 last:pb-0">
      <div className="flex flex-wrap items-start gap-1.5">
        <StatusIcon status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"} />
        <span className="font-medium text-foreground">{finding.code.replaceAll("_", " ")}</span>
        {showTarget && targetId !== "whole_model" && (
          <span className="text-[10.5px] text-muted-foreground">
            ·{" "}
            {selection ? <OwnerLink onClick={() => onSelect(selection)}>{label}</OwnerLink> : label}
          </span>
        )}
      </div>
      {(measured !== null || band.length > 0) && (
        <p className="m-0 pl-5 text-[10.5px] leading-snug">
          {measured !== null && <span className="font-mono text-foreground/90">{measured}</span>}
          {measured !== null && band.length > 0 && (
            <span className="text-muted-foreground"> · </span>
          )}
          <span className={failed ? "text-destructive" : "text-muted-foreground"}>{band}</span>
        </p>
      )}
      {note.length > 0 && (
        <p className="m-0 pl-5 text-[10.5px] leading-relaxed text-muted-foreground">{note}</p>
      )}
    </div>
  );
}

function PredictiveFindings({
  findings,
  entities,
  onSelect,
  showTarget = true,
}: {
  readonly findings: SimulationReport["findings"];
  readonly entities: ModelEntities;
  readonly onSelect: (selection: EntitySelection) => void;
  readonly showTarget?: boolean;
}) {
  const names = entityNameMap(entities);
  if (findings.length === 0) return null;
  const failed = findings.filter(
    (finding) => finding.kind === "evaluated" && finding.outcome === "failed",
  );
  const rest = findings.filter(
    (finding) => finding.kind !== "evaluated" || finding.outcome !== "failed",
  );
  const passedCount = rest.filter(
    (finding) => finding.kind === "evaluated" && finding.outcome === "passed",
  ).length;
  const skippedCount = rest.length - passedCount;
  const summaryParts = [
    passedCount > 0 ? `${passedCount} passed` : null,
    skippedCount > 0 ? `${skippedCount} not evaluated` : null,
  ].flatMap((part) => (part ? [part] : []));
  const expandRest = !showTarget && failed.length === 0 && rest.length <= 2;
  return (
    <div className="space-y-2">
      {failed.map((finding) => (
        <FindingItem
          key={findingKey(finding)}
          finding={finding}
          entities={entities}
          names={names}
          onSelect={onSelect}
          showTarget={showTarget}
        />
      ))}
      {expandRest &&
        rest.map((finding) => (
          <FindingItem
            key={findingKey(finding)}
            finding={finding}
            entities={entities}
            names={names}
            onSelect={onSelect}
            showTarget={showTarget}
          />
        ))}
      {!expandRest && rest.length > 0 && (
        <details>
          <summary className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground hover:text-foreground">
            {passedCount > 0 ? (
              <Check className="size-3.5 shrink-0 text-success" aria-hidden="true" />
            ) : (
              <CircleDashed
                className="size-3.5 shrink-0 text-muted-foreground"
                aria-hidden="true"
              />
            )}
            <span>{summaryParts.join(" · ")}</span>
          </summary>
          <div className="mt-2 space-y-2">
            {rest.map((finding) => (
              <FindingItem
                key={findingKey(finding)}
                finding={finding}
                entities={entities}
                names={names}
                onSelect={onSelect}
                showTarget={showTarget}
              />
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

/** Simulation checks scoped strictly to one selected construct, indicator, edge, or mechanism. */
export function EntitySimulationChecks({
  context,
  targetId,
  showEmpty = false,
}: {
  readonly context: ScopeContext;
  readonly targetId: string | readonly string[];
  readonly showEmpty?: boolean;
}) {
  const targets = typeof targetId === "string" ? [targetId] : targetId;
  const findings = (context.modelSnapshot.simulation?.findings ?? []).filter((finding) => {
    const target = finding.subject.target;
    return typeof target !== "string" && targets.includes(target.id);
  });
  if (findings.length === 0) {
    return showEmpty ? (
      <Section title="Simulation checks">
        <Hint>No simulation checks recorded for this entity.</Hint>
      </Section>
    ) : null;
  }
  return (
    <Section title="Simulation checks" wide>
      <PredictiveFindings
        findings={findings}
        entities={context.entities}
        onSelect={context.select}
        showTarget={false}
      />
    </Section>
  );
}

/**
 * Whole-simulation model scope: the question's outcome (plus certified causal effect) and
 * simulation checks. Every other state & indicator trajectory lives on the graph above, driven by
 * the shared Draws/Arms controls, and opens at full resolution when selected.
 */
export function SimulationEvidence({ context }: { readonly context: ScopeContext }) {
  const { modelSnapshot, entities } = context;
  const simulation = modelSnapshot.simulation;
  const view = context.simulationView ?? DEFAULT_SIMULATION_VIEW;
  const selection = selectionOf(view);
  if (!simulation) {
    return (
      <Section title="Simulation">
        <Hint>No simulation recorded at this version.</Hint>
      </Section>
    );
  }
  const report = simulation;
  const names = new Map(entities.constructs.map((item) => [item.id, humanize(item.name)]));
  const effect = causalEffect(report);
  const outcome = effect?.outcome ?? modelSnapshot.dynamical_model_spec?.outcome ?? null;
  const simulatedOutcome =
    outcome !== null && report.evidence.state_ids.includes(outcome) ? outcome : null;
  const timeRange = `${formatModelDate(report.evidence.times[0], report.evidence.time_origin)} – ${formatModelDate(report.evidence.times.at(-1) ?? report.evidence.times[1], report.evidence.time_origin)}`;
  const timeLabel = (day: number) =>
    `${formatModelDate(day, report.evidence.time_origin)} (day ${day})`;
  const chart = { modelSnapshot, selection, arms: view.arms };
  return (
    <>
      <Section title="The question's outcome" wide>
        <p className="m-0 text-[10.5px] tabular-nums text-muted-foreground">
          {timeRange} · {report.evidence.draws.toLocaleString()}{" "}
          {humanize(report.law.interpretation)} draws
          {report.evidence.assignments.length === 0 ? " · no intervention" : ""}
        </p>
        {report.evidence.assignments.length > 0 && (
          <div className="space-y-0.5 text-[10.5px] text-foreground/90">
            {report.evidence.assignments.map((event) => (
              <p key={`${event.target}-${event.time}`} className="m-0">
                {timeLabel(event.time)}: set{" "}
                <OwnerLink onClick={() => context.select({ kind: "construct", id: event.target })}>
                  {names.get(event.target) ?? event.target}
                </OwnerLink>{" "}
                to {event.value}
              </p>
            ))}
          </div>
        )}
        {simulatedOutcome ? (
          <SimulationHistory
            {...chart}
            id={simulatedOutcome}
            kind="states"
            title={names.get(simulatedOutcome) ?? simulatedOutcome}
            height={176}
          />
        ) : (
          <Hint>The question names no simulated outcome.</Hint>
        )}
        {effect ? (
          <>
            <Hint>
              Certified effect on {humanize(effect.labels[effect.outcome] ?? effect.outcome)} at the
              end of the simulation.
            </Hint>
            <KeyValue
              rows={[
                ["Mean", formatPlain(effect.summary.mean)],
                ["Median", formatPlain(effect.summary.median)],
                [
                  "95% interval",
                  `[${formatPlain(effect.summary.lower_95)}, ${formatPlain(effect.summary.upper_95)}]`,
                ],
                ["Probability positive", formatPlain(effect.summary.prob_positive)],
              ]}
            />
            <SimulationHistory
              {...chart}
              id={effect.outcome}
              kind="effect"
              title="Paired effect"
              height={160}
            />
          </>
        ) : (
          report.evidence.arms.kind === "paired" &&
          "kind" in report.evidence.arms.causal && <Hint>{report.evidence.arms.causal.detail}</Hint>
        )}
      </Section>
      {report.findings.length > 0 && (
        <Section title="Simulation checks" wide>
          <PredictiveFindings
            findings={report.findings}
            entities={entities}
            onSelect={context.select}
          />
        </Section>
      )}
    </>
  );
}
