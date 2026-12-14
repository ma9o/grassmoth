import type { ConstructId, DynamicalModelSpec } from "@grassmoth/api-types";
import { Check } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { durationDays } from "@/lib/model-asset/model-draws";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { humanize } from "@/lib/model-asset/selection";
import { formatModelDate } from "@/lib/utils/format";
import { Hint, KeyValue, OwnerLink, Section, StatusIcon } from "../scope-primitives";

function formatWindow(start: string, horizon: string): string {
  const days = durationDays(horizon);
  return `${formatModelDate(0, start)} – ${formatModelDate(days, start)} (${horizon})`;
}

function formatInterventionTime(start: string, after: string | null): string {
  if (after === null) return `At start (${formatModelDate(0, start)})`;
  return `${formatModelDate(durationDays(after), start)} (after ${after})`;
}

/** The model time domain and the core intervention plan owned by this revision. */
export function QuestionDetails({
  context,
  model,
}: {
  readonly context: ScopeContext;
  readonly model: DynamicalModelSpec;
}) {
  const name = (id: ConstructId) => {
    const construct = context.entities.constructs.find((item) => item.id === id);
    return construct ? (
      <OwnerLink onClick={() => context.select({ kind: "construct", id })}>
        {humanize(construct.name)}
      </OwnerLink>
    ) : (
      <span className="font-mono">{id}</span>
    );
  };
  const query = model.core_query;
  const rows: readonly (readonly [string, ReactNode])[] = [
    ["Outcome", name(model.outcome)],
    [
      "Model window",
      `${formatWindow(model.time.window.start, model.time.window.horizon)}${model.time.step ? `, step ${model.time.step}` : ""}`,
    ],
    ["Core query", formatWindow(query.window.start, query.window.horizon)],
    ...(query.interventions.length > 0
      ? ([
          [
            query.interventions.length === 1 ? "Intervention" : "Interventions",
            <div key="interventions" className="space-y-0.5">
              {query.interventions.map((event) => (
                <div key={`${event.target}-${event.after ?? "start"}`}>
                  {formatInterventionTime(query.window.start, event.after)}: set{" "}
                  {name(event.target)} to {event.value}
                </div>
              ))}
            </div>,
          ],
        ] as const)
      : []),
  ];
  return (
    <Section title="Question" wide>
      <KeyValue rows={rows} />
    </Section>
  );
}

function capitalize(text: string): string {
  return text.length > 0 ? `${text.slice(0, 1).toUpperCase()}${text.slice(1)}` : text;
}

interface CheckItem {
  readonly key: string;
  readonly label: string;
  readonly status: ComponentProps<typeof StatusIcon>["status"];
  readonly detail: string;
}

function CheckRow({ item }: { readonly item: CheckItem }) {
  return (
    <p className="m-0 flex items-start gap-1.5">
      <StatusIcon status={item.status} />
      <span>
        <span className="font-medium">{item.label}</span>: {item.detail}
      </span>
    </p>
  );
}

function PrunedSummary({ context }: { readonly context: ScopeContext }) {
  const pruning = context.result?.action === "edit_model" ? context.result.body.pruning : null;
  if (!pruning) return null;
  const entries: readonly (readonly [string, string])[] = [
    ["Constructs", pruning.constructs.join(", ")],
    ["Edges", pruning.edges.join(", ")],
    ["Parameters", pruning.parameters.join(", ")],
    ["Distributions", pruning.distributions.join(", ")],
  ];
  const rows = entries.filter(([, value]) => value.length > 0);
  if (rows.length === 0) return null;
  const count =
    pruning.constructs.length +
    pruning.edges.length +
    pruning.parameters.length +
    pruning.distributions.length;
  return (
    <details>
      <summary className="flex cursor-pointer items-center gap-1.5 text-[11px] text-warning-foreground hover:text-foreground">
        <StatusIcon status="warning" label="Pruned" />
        <span>
          Pruned {count} {count === 1 ? "entity" : "entities"} outside the outcome component
        </span>
      </summary>
      <div className="mt-1.5 space-y-1 pl-1">
        <Hint>Removed because they do not serve the question.</Hint>
        <KeyValue
          rows={rows.map(([label, value]) => [
            label,
            <span key={label} className="font-mono">
              {value}
            </span>,
          ])}
        />
      </div>
    </details>
  );
}

/** Combined question, specification, identification, and pruning checks; deduplicated by target. */
export function ModelChecks({ context }: { readonly context: ScopeContext }) {
  const treatments = context.modelSnapshot.identification?.treatments ?? {};
  const questionFindings = context.modelSnapshot.question_checks?.findings ?? [];
  const identificationNotes = new Map<ConstructId, string>();
  const questionItems: readonly CheckItem[] = questionFindings.flatMap((finding): CheckItem[] => {
    const subject = finding.subject;
    const targetId = "target" in subject ? subject.target.id : null;
    const detail = finding.kind === "evaluated" ? finding.evidence : finding.detail;
    // Identification findings whose target is already owned by identification.treatments fold into that row.
    if (
      finding.code === "identification" &&
      targetId !== null &&
      treatments[targetId] !== undefined
    ) {
      if (finding.kind !== "evaluated" || finding.outcome !== "passed") {
        identificationNotes.set(targetId, detail);
      }
      return [];
    }
    return [
      {
        key: `question:${finding.code}:${JSON.stringify(subject)}`,
        label: "outcome" in subject ? "Outcome" : `Core query · ${humanize(finding.code)}`,
        status: finding.kind === "evaluated" ? finding.outcome : "not_evaluated",
        detail,
      },
    ];
  });
  const specItems: readonly CheckItem[] = (context.modelSnapshot.specification ?? []).map(
    (finding) => ({
      key: `spec:${finding.code}:${finding.subject}`,
      label: capitalize(humanize(finding.code)),
      status: finding.kind === "evaluated" ? finding.outcome : "not_evaluated",
      detail: finding.kind === "evaluated" ? finding.evidence : finding.detail,
    }),
  );
  const constructName = (id: ConstructId) =>
    humanize(context.entities.constructById.get(id)?.name ?? id);
  const treatmentRows = context.entities.constructs.flatMap((construct) => {
    const finding = treatments[construct.id];
    return finding ? [{ construct, finding }] : [];
  });
  const identified = treatmentRows.filter((row) => row.finding.status === "identified");
  const unidentified = treatmentRows.filter((row) => row.finding.status === "not_identified");
  const pruning = context.result?.action === "edit_model" ? context.result.body.pruning : null;
  const hasPruned =
    pruning !== null &&
    (pruning.constructs.length > 0 ||
      pruning.edges.length > 0 ||
      pruning.parameters.length > 0 ||
      pruning.distributions.length > 0);
  const all = [...questionItems, ...specItems];
  if (all.length === 0 && treatmentRows.length === 0 && !hasPruned) return null;
  const attention = all.filter((item) => item.status !== "passed");
  const passed = all.filter((item) => item.status === "passed");
  const hasAttention = attention.length > 0 || unidentified.length > 0 || hasPruned;
  return (
    <Section title="Checks" wide={hasAttention}>
      {attention.map((item) => (
        <CheckRow key={item.key} item={item} />
      ))}
      {unidentified.map(({ construct, finding }) => {
        const note = identificationNotes.get(construct.id);
        return (
          <p key={`id:${construct.id}`} className="m-0 flex items-start gap-1.5">
            <StatusIcon status="failed" label="Not identified" />
            <span>
              <OwnerLink onClick={() => context.select({ kind: "construct", id: construct.id })}>
                {humanize(construct.name)}
              </OwnerLink>
              {finding.status === "not_identified" && finding.confounders.length > 0
                ? `: confounded by ${finding.confounders.map((cid) => constructName(cid)).join(", ")}`
                : ": not identified"}
              {note ? ` · ${note}` : null}
            </span>
          </p>
        );
      })}
      <PrunedSummary context={context} />
      {passed.length > 0 && (
        <details>
          <summary className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground hover:text-foreground">
            <Check className="size-3.5 shrink-0 text-success" aria-hidden="true" />
            <span>
              {passed.length} {passed.length === 1 ? "check" : "checks"} passed
            </span>
          </summary>
          <div className="mt-1.5 space-y-1.5 pl-1">
            {passed.map((item) => (
              <CheckRow key={item.key} item={item} />
            ))}
          </div>
        </details>
      )}
      {identified.length > 0 && (
        <details>
          <summary className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground hover:text-foreground">
            <Check className="size-3.5 shrink-0 text-success" aria-hidden="true" />
            <span>
              {identified.length} {identified.length === 1 ? "treatment" : "treatments"} identified
            </span>
          </summary>
          <div className="mt-1.5 space-y-1.5 pl-1 text-[11px]">
            {identified.map(({ construct, finding }) => (
              <p key={construct.id} className="m-0 leading-snug">
                <OwnerLink onClick={() => context.select({ kind: "construct", id: construct.id })}>
                  {humanize(construct.name)}
                </OwnerLink>
                {finding.status === "identified" && (
                  <span className="ml-1.5 font-mono text-[10px] text-muted-foreground">
                    {finding.estimand}
                  </span>
                )}
              </p>
            ))}
          </div>
        </details>
      )}
    </Section>
  );
}
