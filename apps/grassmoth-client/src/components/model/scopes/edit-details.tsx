import type {
  DistributionId,
  DynamicalModelSpec,
  ModelDiffOutput,
  ModelSnapshot,
} from "@grassmoth/api-types";
import type { ReactNode } from "react";
import { useModelSnapshot } from "@/lib/hooks/use-model-snapshot";
import {
  modelConstructs,
  modelEdges,
  modelParameters,
  presentEntries,
} from "@/lib/model-accessors";
import { producingCall } from "@/lib/model-asset/call-dependencies";
import { parameterOwner } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { type EntitySelection, humanize } from "@/lib/model-asset/selection";
import { cn } from "@/lib/utils";
import { Hint, OwnerLink, Section } from "../scope-primitives";

type ChangeKind = "Added" | "Updated" | "Removed";

const KIND_DOT: Record<ChangeKind, string> = {
  Added: "bg-emerald-600",
  Updated: "bg-amber-500",
  Removed: "bg-rose-600",
};

function DefinitionChange({
  context,
  kind,
  title,
  label,
  selection,
  value,
}: {
  readonly context: ScopeContext;
  readonly kind: ChangeKind;
  readonly title: string;
  readonly label: string;
  readonly selection: EntitySelection | null;
  readonly value: unknown;
}) {
  return (
    <div className="border-b border-border/55 pb-2 last:border-b-0 last:pb-0">
      <p className="m-0 leading-snug">
        <span
          aria-hidden="true"
          className={cn("mr-1.5 inline-block size-1.5 rounded-full align-middle", KIND_DOT[kind])}
        />
        {selection ? (
          <>
            <span className="text-muted-foreground">{title} · </span>
            <OwnerLink onClick={() => context.select(selection)}>{humanize(label)}</OwnerLink>
          </>
        ) : (
          <span className="font-medium text-foreground">{`${title} · ${humanize(label)}`}</span>
        )}
      </p>
      {value !== null && (
        <details className="mt-1 pl-3 text-[11px]">
          <summary className="cursor-pointer text-muted-foreground transition-colors hover:text-foreground">
            Changed definition
          </summary>
          <pre className="workbench-scroll mt-1.5 max-h-48 overflow-auto rounded-md border border-border/70 bg-surface-subtle p-2 font-mono text-[10px] whitespace-pre-wrap">
            {JSON.stringify(value, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
}

function changeKind(removed: boolean, existed: boolean): ChangeKind {
  if (removed) return "Removed";
  if (existed) return "Updated";
  return "Added";
}

function distributionOwnerLabel(spec: DynamicalModelSpec | null, id: DistributionId): string {
  const owners = [...modelParameters(spec), ...modelConstructs(spec)].filter(
    (item) => item.distribution === id,
  );
  if (owners.length > 0) return owners.map((item) => item.name).join(", ");
  const layout = spec?.law_layouts[id];
  if (!layout) return id;
  const parameterNames = layout.parameters.map(
    ([paramId]) => spec.parameters[paramId]?.name ?? paramId,
  );
  const constructNames = layout.constructs.map(
    (constructId) => spec.constructs[constructId]?.name ?? constructId,
  );
  const combined = [...constructNames, ...parameterNames];
  return combined.length > 0 ? combined.join(", ") : id;
}

function ChangeGroupSection({
  title,
  items,
  wide = false,
}: {
  readonly title: string;
  readonly items: readonly ReactNode[];
  readonly wide?: boolean;
}) {
  if (items.length === 0) return null;
  return (
    <Section title={title} wide={wide}>
      {items}
    </Section>
  );
}

function ModelChanges({
  context,
  report,
  before,
}: {
  readonly context: ScopeContext;
  readonly report: ModelDiffOutput;
  readonly before: DynamicalModelSpec | null;
}) {
  const { changes } = report;
  const after = context.modelSnapshot.dynamical_model_spec;
  if (Object.keys(changes).length === 0) {
    return (
      <Section title="Model comparison" wide>
        <Hint>No spec changes.</Hint>
      </Section>
    );
  }
  const constructItems = presentEntries(changes.constructs ?? {}).map(([id, patch]) => {
    const spec = patch === null ? before : after;
    const definition = modelConstructs(spec).find((item) => item.id === id);
    const kind = changeKind(patch === null, before?.constructs[id] !== undefined);
    return (
      <DefinitionChange
        key={id}
        context={context}
        kind={kind}
        title={`${kind} construct`}
        label={definition?.name ?? id}
        selection={patch === null ? null : { kind: "construct", id }}
        value={patch}
      />
    );
  });
  const edgeItems = presentEntries(changes.edges ?? {}).map(([id, patch]) => {
    const spec = patch === null ? before : after;
    const edge = modelEdges(spec).find((item) => item.id === id);
    const name = (identity: string) =>
      modelConstructs(spec).find((item) => item.id === identity)?.name ?? identity;
    const kind = changeKind(patch === null, before?.edges[id] !== undefined);
    return (
      <DefinitionChange
        key={id}
        context={context}
        kind={kind}
        title={`${kind} edge`}
        label={edge ? `${name(edge.cause.id)} → ${name(edge.effect.id)}` : id}
        selection={patch === null ? null : { kind: "edge", id }}
        value={patch}
      />
    );
  });
  const parameterItems = presentEntries(changes.parameters ?? {}).map(([id, patch]) => {
    const spec = patch === null ? before : after;
    const parameter = modelParameters(spec).find((item) => item.id === id);
    const owner = parameterOwner(context.entities, id);
    const kind = changeKind(patch === null, before?.parameters[id] !== undefined);
    return (
      <DefinitionChange
        key={id}
        context={context}
        kind={kind}
        title={`${kind} parameter`}
        label={parameter?.name ?? id}
        selection={patch === null ? null : (owner?.selection ?? null)}
        value={patch}
      />
    );
  });
  const lawItems = [
    ...presentEntries(changes.distributions ?? {}).map(([id, patch]) => {
      const spec = patch === null ? before : after;
      const kind = changeKind(patch === null, before?.distributions[id] !== undefined);
      return (
        <DefinitionChange
          key={`dist:${id}`}
          context={context}
          kind={kind}
          title={`${kind} law`}
          label={distributionOwnerLabel(spec, id)}
          selection={null}
          value={patch}
        />
      );
    }),
    ...presentEntries(changes.law_layouts ?? {}).map(([id, patch]) => {
      const spec = patch === null ? before : after;
      const kind = changeKind(patch === null, before?.law_layouts[id] !== undefined);
      return (
        <DefinitionChange
          key={`layout:${id}`}
          context={context}
          kind={kind}
          title={`${kind} law coordinates`}
          label={distributionOwnerLabel(spec, id)}
          selection={null}
          value={patch}
        />
      );
    }),
  ];
  const settingItems = (["question", "outcome", "time", "core_query"] as const).flatMap((field) =>
    changes[field] === undefined
      ? []
      : [
          <DefinitionChange
            key={field}
            context={context}
            kind="Updated"
            title="Updated"
            label={field}
            selection={null}
            value={{ [field]: changes[field] }}
          />,
        ],
  );
  return (
    <>
      <ChangeGroupSection title="Constructs" items={constructItems} />
      <ChangeGroupSection title="Edges" items={edgeItems} />
      <ChangeGroupSection title="Parameters" items={parameterItems} />
      <ChangeGroupSection title="Laws & coordinates" items={lawItems} />
      <ChangeGroupSection title="Settings" items={settingItems} />
    </>
  );
}

/** The saved patch against its recorded base, once both are read. */
function ModelComparisonContent({
  context,
  report,
  error,
  base,
}: {
  readonly context: ScopeContext;
  readonly report: ModelDiffOutput | null;
  readonly error: Readonly<Error> | null;
  readonly base: ModelSnapshot | undefined;
}) {
  if (error) {
    return (
      <Section title="Model comparison" wide>
        <p role="alert" className="text-destructive">
          Unable to read the comparison base: {error.message}
        </p>
      </Section>
    );
  }
  if (report && base) {
    return <ModelChanges context={context} report={report} before={base.dynamical_model_spec} />;
  }
  return (
    <Section title="Model comparison" wide>
      <Hint>Reading the saved comparison…</Hint>
    </Section>
  );
}

export function ModelComparisonDetails({ context }: { readonly context: ScopeContext }) {
  const report = context.result?.action === "model_diff" ? context.result.body : null;
  const request = producingCall(context.ticks, context.result?.commit_id)?.record.attempt.request;
  const before = useModelSnapshot(
    context.modelSnapshot.workspace_id,
    request?.action === "model_diff" ? request.input.before_ref : undefined,
    report !== null,
  );
  return (
    <ModelComparisonContent
      context={context}
      report={report}
      error={before.error}
      base={before.data}
    />
  );
}
