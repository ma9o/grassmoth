import type {
  DensityCurve,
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
import {
  type ChangeKind,
  changeKind,
  coveredDistributionIds,
  formatDistSummary,
  formatDistTransition,
  scalarPriorCurve,
  summarizePatch,
} from "@/lib/model-asset/model-diff-summary";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { type EntitySelection, humanize } from "@/lib/model-asset/selection";
import { cn } from "@/lib/utils";
import { Hint, OwnerLink, Section } from "../scope-primitives";
import { PriorDiffChart } from "./entity-diff-comparison";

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
  summary,
  selection,
  value,
  beforeCurve = null,
  afterCurve = null,
}: {
  readonly context: ScopeContext;
  readonly kind: ChangeKind;
  readonly title: string;
  readonly label: string;
  readonly summary: string | null;
  readonly selection: EntitySelection | null;
  readonly value: unknown;
  readonly beforeCurve?: DensityCurve | null;
  readonly afterCurve?: DensityCurve | null;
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
      {summary && (
        <p className="mt-0.5 mb-0 pl-3 text-[10.5px] leading-snug text-muted-foreground">
          {summary}
        </p>
      )}
      {(beforeCurve !== null || afterCurve !== null) && (
        <div className="mt-1 pl-3">
          <PriorDiffChart
            label={`${humanize(label)}: distribution change`}
            beforeCurve={beforeCurve}
            afterCurve={afterCurve}
            height={44}
          />
        </div>
      )}
      {value !== null && (
        <details className="mt-1 pl-3 text-[10px]">
          <summary className="cursor-pointer text-muted-foreground/80 transition-colors hover:text-foreground">
            Raw patch
          </summary>
          <pre className="workbench-scroll mt-1 max-h-40 overflow-auto rounded-md border border-border/70 bg-surface-subtle p-2 font-mono text-[10px] whitespace-pre-wrap">
            {JSON.stringify(value, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
}

function distributionOwner(
  context: ScopeContext,
  spec: DynamicalModelSpec | null,
  id: DistributionId,
): { readonly label: string; readonly selection: EntitySelection | null } {
  const params = modelParameters(spec).filter((item) => item.distribution === id);
  const constructs = modelConstructs(spec).filter((item) => item.distribution === id);
  const owners = [...constructs, ...params];
  if (owners.length > 0) {
    let selection: EntitySelection | null = null;
    if (owners.length === 1 && constructs[0]) {
      selection = { kind: "construct", id: constructs[0].id };
    } else if (owners.length === 1 && params[0]) {
      selection = parameterOwner(context.entities, params[0].id)?.selection ?? null;
    }
    return { label: owners.map((item) => item.name).join(", "), selection };
  }
  const layout = spec?.law_layouts[id];
  if (!layout) return { label: id, selection: null };
  const parameterNames = layout.parameters.map(
    ([paramId]) => spec.parameters[paramId]?.name ?? paramId,
  );
  const constructNames = layout.constructs.map(
    (constructId) => spec.constructs[constructId]?.name ?? constructId,
  );
  const combined = [...constructNames, ...parameterNames];
  return { label: combined.length > 0 ? combined.join(", ") : id, selection: null };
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

function standaloneLawItems({
  context,
  changes,
  before,
  after,
  coveredDistIds,
}: {
  readonly context: ScopeContext;
  readonly changes: ModelDiffOutput["changes"];
  readonly before: DynamicalModelSpec | null;
  readonly after: DynamicalModelSpec | null;
  readonly coveredDistIds: ReadonlySet<DistributionId>;
}): readonly ReactNode[] {
  const distEntries = new Map(presentEntries(changes.distributions ?? {}));
  const layoutEntries = new Map(presentEntries(changes.law_layouts ?? {}));
  const ids = [...new Set([...distEntries.keys(), ...layoutEntries.keys()])].filter(
    (id) => !coveredDistIds.has(id),
  );
  return ids.map((id) => {
    const distPatch = distEntries.get(id);
    const layoutPatch = layoutEntries.get(id);
    const removed = distPatch === null || (distPatch === undefined && layoutPatch === null);
    const existed =
      before?.distributions[id] !== undefined || before?.law_layouts[id] !== undefined;
    const kind = changeKind(removed, existed);
    const spec = removed ? before : after;
    const owner = distributionOwner(context, spec, id);
    const beforeDist = before?.distributions[id];
    const afterDist = after?.distributions[id];
    const beforeText = formatDistSummary(beforeDist, before, id);
    const afterText = formatDistSummary(afterDist, after, id);
    const distSummary = formatDistTransition(kind, beforeText, afterText);
    const layoutNote = layoutPatch === undefined ? null : "coordinates updated";
    const summary = [distSummary, layoutNote].filter((part) => part !== null).join(" · ") || null;
    const rawValue =
      distPatch !== undefined && layoutPatch !== undefined
        ? { distribution: distPatch, law_layout: layoutPatch }
        : (distPatch ?? layoutPatch ?? null);
    return (
      <DefinitionChange
        key={`law:${id}`}
        context={context}
        kind={kind}
        title={`${kind} law`}
        label={owner.label}
        summary={summary}
        selection={removed ? null : owner.selection}
        beforeCurve={scalarPriorCurve(beforeDist, before, id)}
        afterCurve={scalarPriorCurve(afterDist, after, id)}
        value={rawValue}
      />
    );
  });
}

interface ChangeBuilderInput {
  readonly context: ScopeContext;
  readonly changes: ModelDiffOutput["changes"];
  readonly before: DynamicalModelSpec | null;
  readonly after: DynamicalModelSpec | null;
}

function buildConstructItems({
  context,
  changes,
  before,
  after,
}: ChangeBuilderInput): readonly ReactNode[] {
  return presentEntries(changes.constructs ?? {}).map(([id, patch]) => {
    const spec = patch === null ? before : after;
    const definition = modelConstructs(spec).find((item) => item.id === id);
    const kind = changeKind(patch === null, before?.constructs[id] !== undefined);
    const beforeDistId = before?.constructs[id]?.distribution ?? null;
    const afterDistId = definition?.distribution ?? null;
    const beforeDist = beforeDistId ? before?.distributions[beforeDistId] : undefined;
    const afterDist = afterDistId ? after?.distributions[afterDistId] : undefined;
    const beforeText = beforeDistId ? formatDistSummary(beforeDist, before, beforeDistId) : null;
    const afterText = afterDistId ? formatDistSummary(afterDist, after, afterDistId) : null;
    const distLine = patch === null ? null : formatDistTransition(kind, beforeText, afterText);
    const baseSummary = patch === null ? "Removed from model" : summarizePatch(patch);
    const summary = [distLine, baseSummary].filter((part) => part !== null).join(" · ") || null;
    return (
      <DefinitionChange
        key={id}
        context={context}
        kind={kind}
        title={`${kind} construct`}
        label={definition?.name ?? id}
        summary={summary}
        selection={patch === null ? null : { kind: "construct", id }}
        beforeCurve={scalarPriorCurve(beforeDist, before, beforeDistId)}
        afterCurve={scalarPriorCurve(afterDist, after, afterDistId)}
        value={patch}
      />
    );
  });
}

function buildParameterItems({
  context,
  changes,
  before,
  after,
}: ChangeBuilderInput): readonly ReactNode[] {
  return presentEntries(changes.parameters ?? {}).map(([id, patch]) => {
    const spec = patch === null ? before : after;
    const parameter = modelParameters(spec).find((item) => item.id === id);
    const owner = parameterOwner(context.entities, id);
    const kind = changeKind(patch === null, before?.parameters[id] !== undefined);
    const beforeDistId = before?.parameters[id]?.distribution ?? null;
    const afterDistId = parameter?.distribution ?? null;
    const beforeDist = beforeDistId ? before?.distributions[beforeDistId] : undefined;
    const afterDist = afterDistId ? after?.distributions[afterDistId] : undefined;
    const beforeText = beforeDistId ? formatDistSummary(beforeDist, before, beforeDistId) : null;
    const afterText = afterDistId ? formatDistSummary(afterDist, after, afterDistId) : null;
    const distLine = kind === "Removed" ? null : formatDistTransition(kind, beforeText, afterText);
    const recordLine = patch === null ? "Removed from model" : summarizePatch(patch);
    const summary = [distLine, recordLine].filter((part) => part !== null).join(" · ") || null;
    return (
      <DefinitionChange
        key={id}
        context={context}
        kind={kind}
        title={`${kind} parameter`}
        label={parameter?.name ?? id}
        summary={summary}
        selection={patch === null ? null : (owner?.selection ?? null)}
        beforeCurve={scalarPriorCurve(beforeDist, before, beforeDistId)}
        afterCurve={scalarPriorCurve(afterDist, after, afterDistId)}
        value={patch}
      />
    );
  });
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
  const input: ChangeBuilderInput = { context, changes, before, after };
  const coveredDistIds = coveredDistributionIds(changes, before, after);
  const constructItems = buildConstructItems(input);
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
        summary={patch === null ? "Removed from model" : summarizePatch(patch)}
        selection={patch === null ? null : { kind: "edge", id }}
        value={patch}
      />
    );
  });
  const parameterItems = buildParameterItems(input);
  const standaloneLaws = standaloneLawItems({ ...input, coveredDistIds });
  const parameterAndLawItems = [...parameterItems, ...standaloneLaws];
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
            summary={summarizePatch(changes[field])}
            selection={null}
            value={{ [field]: changes[field] }}
          />,
        ],
  );
  return (
    <>
      <ChangeGroupSection title="Constructs" items={constructItems} />
      <ChangeGroupSection title="Edges" items={edgeItems} />
      <ChangeGroupSection title="Parameters & laws" items={parameterAndLawItems} wide />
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
