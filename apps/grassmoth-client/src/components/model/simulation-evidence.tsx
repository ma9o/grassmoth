import type { SimulationReport } from "@grassmoth/api-types";
import { Check } from "lucide-react";
import { useState } from "react";
import type { ArmChoice } from "@/components/charts/series-adapters";
import { ALL_DRAWS, type DrawSelection } from "@/lib/hooks/use-visuals";
import { type ModelEntities, resolveEntity } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { formatPlain, humanize } from "@/lib/model-asset/selection";
import { causalEffect } from "@/lib/simulation-report";
import { formatModelDate } from "@/lib/utils/format";
import { Hint, KeyValue, Section, StatusIcon } from "./scope-primitives";
import { SimulationHistory } from "./scopes/recorded-history";

type DrawMode = "all" | 24 | 1;

interface SimulationView {
  readonly mode: DrawMode;
  readonly start: number;
  readonly arms: ArmChoice;
}

const selectionOf = (view: SimulationView): DrawSelection =>
  view.mode === "all" ? ALL_DRAWS : { start: view.start, count: view.mode };

function drawModeLabel(mode: DrawMode, total: number): string {
  if (mode === "all") return `All ${total}`;
  if (mode === 1) return "One";
  return `${mode}`;
}

function Choice({
  pressed,
  onClick,
  children,
}: {
  readonly pressed: boolean;
  readonly onClick: () => void;
  readonly children: string;
}) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onClick}
      className="cursor-pointer rounded-[5px] px-2 py-0.5 text-[10.5px] font-medium text-muted-foreground transition-colors hover:text-foreground aria-pressed:bg-card aria-pressed:text-foreground aria-pressed:shadow-[0_1px_2px_rgba(15,23,42,0.08)]"
    >
      {children}
    </button>
  );
}

/** One control for every chart of the simulation: which draws, and which arms. */
function SimulationControls({
  view,
  onChange,
  total,
  paired,
}: {
  readonly view: SimulationView;
  readonly onChange: (view: SimulationView) => void;
  readonly total: number;
  readonly paired: boolean;
}) {
  const page = view.mode === "all" ? total : view.mode;
  return (
    <div
      className="flex flex-wrap items-center gap-x-3 gap-y-1.5"
      role="group"
      aria-label="Shown draws"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
          Draws
        </span>
        <div className="inline-flex items-center rounded-md border border-border/80 bg-surface-subtle p-0.5">
          {(["all", 24, 1] as const).map((mode) => (
            <Choice
              key={mode}
              pressed={view.mode === mode}
              onClick={() => onChange({ ...view, mode, start: 0 })}
            >
              {drawModeLabel(mode, total)}
            </Choice>
          ))}
        </div>
        {view.mode !== "all" && (
          <span className="flex items-center gap-1 font-mono text-[10.5px] tabular-nums text-muted-foreground">
            <button
              type="button"
              aria-label="Previous draws"
              disabled={view.start === 0}
              className="cursor-pointer rounded px-1 hover:bg-accent hover:text-foreground disabled:cursor-default disabled:opacity-30"
              onClick={() => onChange({ ...view, start: Math.max(0, view.start - page) })}
            >
              ←
            </button>
            {view.start + 1}
            {page > 1 ? `–${Math.min(view.start + page, total)}` : ""} of {total}
            <button
              type="button"
              aria-label="Next draws"
              disabled={view.start + page >= total}
              className="cursor-pointer rounded px-1 hover:bg-accent hover:text-foreground disabled:cursor-default disabled:opacity-30"
              onClick={() => onChange({ ...view, start: view.start + page })}
            >
              →
            </button>
          </span>
        )}
      </div>
      {paired && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
            Arms
          </span>
          <div className="inline-flex items-center rounded-md border border-border/80 bg-surface-subtle p-0.5">
            {(
              [
                ["both", "Both"],
                ["reference", "Reference"],
                ["intervened", "Intervened"],
              ] as const
            ).map(([arms, label]) => (
              <Choice
                key={arms}
                pressed={view.arms === arms}
                onClick={() => onChange({ ...view, arms })}
              >
                {label}
              </Choice>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * The selected simulation: the question's outcome first, then every state and simulated
 * observation in the same chart, all following one draw and arm control.
 */
export function SimulationEvidence({ context }: { readonly context: ScopeContext }) {
  const { modelSnapshot, entities } = context;
  const simulation = modelSnapshot.simulation;
  const [view, setView] = useState<SimulationView>({ mode: "all", start: 0, arms: "both" });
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
                {timeLabel(event.time)}: set {names.get(event.target) ?? event.target} to{" "}
                {event.value}
              </p>
            ))}
          </div>
        )}
        <SimulationControls
          view={view}
          onChange={setView}
          total={report.evidence.draws}
          paired={report.evidence.arms.kind === "paired"}
        />
        {simulatedOutcome ? (
          <SimulationHistory
            {...chart}
            id={simulatedOutcome}
            kind="states"
            title={names.get(simulatedOutcome) ?? simulatedOutcome}
            height={190}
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
      <Section title="States" wide>
        <div className="grid grid-cols-2 gap-2.5">
          {report.evidence.state_ids
            .filter((id) => id !== simulatedOutcome)
            .map((id) => (
              <SimulationHistory
                key={id}
                {...chart}
                id={id}
                kind="states"
                title={names.get(id) ?? id}
                height={96}
              />
            ))}
        </div>
      </Section>
      <Section title="Simulated observations" wide>
        <div className="grid grid-cols-2 gap-2.5">
          {report.evidence.observation_layout.variables.map((variable) => (
            <SimulationHistory
              key={variable.id}
              {...chart}
              id={variable.id}
              kind="indicators"
              title={humanize(variable.name)}
              height={96}
            />
          ))}
        </div>
      </Section>
      {report.findings.length > 0 && (
        <Section title="Simulation checks" wide>
          <PredictiveFindings findings={report.findings} entities={entities} />
        </Section>
      )}
    </>
  );
}

type SimulationFinding = SimulationReport["findings"][number];

const findingKey = (finding: SimulationFinding) =>
  `${finding.code}-${typeof finding.subject.target === "string" ? finding.subject.target : finding.subject.target.id}`;

function FindingItem({
  finding,
  names,
}: {
  readonly finding: SimulationFinding;
  readonly names: ReadonlyMap<string, string>;
}) {
  const target =
    typeof finding.subject.target === "string" ? finding.subject.target : finding.subject.target.id;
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
  return (
    <div className="space-y-0.5 border-b border-border/50 pb-2 text-[11px] last:border-b-0 last:pb-0">
      <div className="flex items-start gap-1.5">
        <StatusIcon status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"} />
        <span className="font-medium text-foreground">{finding.code.replaceAll("_", " ")}</span>
        {target !== "whole_model" && (
          <span className="truncate text-[10.5px] text-muted-foreground">
            · {humanize(names.get(target) ?? target)}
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

export function PredictiveFindings({
  findings,
  entities,
}: {
  readonly findings: SimulationReport["findings"];
  readonly entities: ModelEntities;
}) {
  const names = new Map<string, string>([
    ...[...entities.constructs, ...entities.indicators].map((entity): [string, string] => [
      "observation" in entity ? entity.observation.id : entity.id,
      "observation" in entity ? entity.observation.name : entity.name,
    ]),
    ...entities.edges.flatMap((edge): [string, string][] => {
      const entity = resolveEntity(entities, { kind: "edge", id: edge.id });
      return entity ? [[edge.id, entity.label]] : [];
    }),
  ]);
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
  return (
    <div className="space-y-2">
      {failed.map((finding) => (
        <FindingItem key={findingKey(finding)} finding={finding} names={names} />
      ))}
      {rest.length > 0 && (
        <details>
          <summary className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground hover:text-foreground">
            <Check className="size-3.5 shrink-0 text-success" aria-hidden="true" />
            <span>{summaryParts.join(" · ")}</span>
          </summary>
          <div className="mt-2 space-y-2">
            {rest.map((finding) => (
              <FindingItem key={findingKey(finding)} finding={finding} names={names} />
            ))}
          </div>
        </details>
      )}
    </div>
  );
}
