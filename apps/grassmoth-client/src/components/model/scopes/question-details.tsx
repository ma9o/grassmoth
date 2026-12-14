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

/** Combined question, specification, and identification checks; issues stay expanded and passing checks fold. */
export function ModelChecks({ context }: { readonly context: ScopeContext }) {
  const questionItems: readonly CheckItem[] = (
    context.modelSnapshot.question_checks?.findings ?? []
  ).map((finding) => {
    const subject = finding.subject;
    return {
      key: `question:${finding.code}:${JSON.stringify(subject)}`,
      label: "outcome" in subject ? "Outcome" : `Core query · ${humanize(finding.code)}`,
      status: finding.kind === "evaluated" ? finding.outcome : "not_evaluated",
      detail: finding.kind === "evaluated" ? finding.evidence : finding.detail,
    };
  });
  const specItems: readonly CheckItem[] = (context.modelSnapshot.specification ?? []).map(
    (finding) => ({
      key: `spec:${finding.code}:${finding.subject}`,
      label: capitalize(humanize(finding.code)),
      status: finding.kind === "evaluated" ? finding.outcome : "not_evaluated",
      detail: finding.kind === "evaluated" ? finding.evidence : finding.detail,
    }),
  );
  const treatments = context.modelSnapshot.identification?.treatments ?? {};
  const constructName = (id: ConstructId) =>
    humanize(context.entities.constructById.get(id)?.name ?? id);
  const treatmentRows = context.entities.constructs.flatMap((construct) => {
    const finding = treatments[construct.id];
    return finding ? [{ construct, finding }] : [];
  });
  const identified = treatmentRows.filter((row) => row.finding.status === "identified");
  const unidentified = treatmentRows.filter((row) => row.finding.status === "not_identified");
  const all = [...questionItems, ...specItems];
  if (all.length === 0 && treatmentRows.length === 0) return null;
  const attention = all.filter((item) => item.status !== "passed");
  const passed = all.filter((item) => item.status === "passed");
  const hasAttention = attention.length > 0 || unidentified.length > 0;
  return (
    <Section title="Checks" wide={hasAttention}>
      {attention.map((item) => (
        <CheckRow key={item.key} item={item} />
      ))}
      {unidentified.map(({ construct, finding }) => (
        <p key={`id:${construct.id}`} className="m-0 flex items-start gap-1.5">
          <StatusIcon status="failed" label="Not identified" />
          <span>
            <OwnerLink onClick={() => context.select({ kind: "construct", id: construct.id })}>
              {humanize(construct.name)}
            </OwnerLink>
            {finding.status === "not_identified" && finding.confounders.length > 0
              ? `: confounded by ${finding.confounders.map((cid) => constructName(cid)).join(", ")}`
              : ": not identified"}
          </span>
        </p>
      ))}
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

/** Entities removed during edit_model because they do not serve the question. */
export function PrunedEntities({ context }: { readonly context: ScopeContext }) {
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
  return (
    <Section title="Pruned">
      <Hint>Entities removed because they do not serve the question.</Hint>
      <KeyValue
        rows={rows.map(([label, value]) => [
          label,
          <span key={label} className="font-mono">
            {value}
          </span>,
        ])}
      />
    </Section>
  );
}
