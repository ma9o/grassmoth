import type { ConstructId, DynamicalModelSpec } from "@grassmoth/api-types";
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
  return (
    <Section title="Question" wide>
      <Hint>Outcome: {name(model.outcome)}</Hint>
      <Hint>
        Model: {formatWindow(model.time.window.start, model.time.window.horizon)}
        {model.time.step ? `, step ${model.time.step}` : ""}
      </Hint>
      <div className="border-t pt-2">
        <p className="m-0 font-medium">Core query</p>
        <Hint>{formatWindow(query.window.start, query.window.horizon)}</Hint>
        {query.interventions.map((event) => (
          <p key={`${event.target}-${event.after ?? "start"}`} className="m-0">
            {formatInterventionTime(query.window.start, event.after)}: set {name(event.target)} to{" "}
            {event.value}
          </p>
        ))}
      </div>
    </Section>
  );
}

/** Every check of the question against the model and record, passing or not. */
export function QuestionChecks({ context }: { readonly context: ScopeContext }) {
  const checks = context.modelSnapshot.question_checks;
  if (!checks) return null;
  return (
    <Section title="Question checks" wide>
      {checks.findings.map((finding) => {
        const subject = finding.subject;
        const label = "outcome" in subject ? "Outcome" : `Core query · ${humanize(finding.code)}`;
        return (
          <p
            key={`${finding.code}:${JSON.stringify(subject)}`}
            className="m-0 flex items-start gap-1.5"
          >
            <StatusIcon status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"} />
            <span>
              <span className="font-medium">{label}</span>:{" "}
              {finding.kind === "evaluated" ? finding.evidence : finding.detail}
            </span>
          </p>
        );
      })}
    </Section>
  );
}

function capitalize(text: string): string {
  return text.length > 0 ? `${text.slice(0, 1).toUpperCase()}${text.slice(1)}` : text;
}

/** Model-wide specification checks produced when editing the model. */
export function SpecificationChecks({ context }: { readonly context: ScopeContext }) {
  const findings = context.modelSnapshot.specification;
  if (!findings || findings.length === 0) return null;
  return (
    <Section title="Specification checks" wide>
      {findings.map((finding) => (
        <p key={`${finding.code}:${finding.subject}`} className="m-0 flex items-start gap-1.5">
          <StatusIcon status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"} />
          <span>
            <span className="font-medium">{capitalize(humanize(finding.code))}</span>:{" "}
            {finding.kind === "evaluated" ? finding.evidence : finding.detail}
          </span>
        </p>
      ))}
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
