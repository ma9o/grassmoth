import type {
  DensityCurve,
  DistributionId,
  DynamicalModelSpec,
  ModelDiffOutput,
  ParameterId,
} from "@grassmoth/api-types";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { type DensityLayer, DistributionChart } from "@/components/charts/distribution-chart";
import { useModelSnapshot } from "@/lib/hooks/use-model-snapshot";
import { producingCall } from "@/lib/model-asset/call-dependencies";
import { indexModel, type ModelEntities } from "@/lib/model-asset/entities";
import { type Equation, mechanismEquation, readingLine } from "@/lib/model-asset/equations";
import { ownLawUses } from "@/lib/model-asset/laws";
import {
  type ChangeKind,
  changeKind,
  formatDistSummary,
  formatDistTransition,
  scalarPriorCurve,
  summarizePatch,
} from "@/lib/model-asset/model-diff-summary";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { type EntitySelection, humanize } from "@/lib/model-asset/selection";
import { Phrases } from "../equation-text";
import { Callout, Section } from "../scope-primitives";

const CALLOUT_TONE: Record<ChangeKind, "ok" | "warn" | "bad"> = {
  Added: "ok",
  Updated: "warn",
  Removed: "bad",
};

/** Compact inline before-vs-after prior density plot reusing DistributionChart vocabulary. */
export function PriorDiffChart({
  label,
  beforeCurve,
  afterCurve,
  height = 46,
}: {
  readonly label: string;
  readonly beforeCurve: DensityCurve | null;
  readonly afterCurve: DensityCurve | null;
  readonly height?: number;
}) {
  const layers: DensityLayer[] = [
    ...(beforeCurve
      ? [
          {
            key: "before",
            label: "Before",
            color: CHART_COLORS.reference,
            curve: beforeCurve,
            dashed: true,
            weight: 1.25,
          },
        ]
      : []),
    ...(afterCurve
      ? [
          {
            key: "after",
            label: "After",
            color: beforeCurve ? CHART_COLORS.intervened : CHART_COLORS.prior,
            curve: afterCurve,
            fill: 0.14,
            weight: 1.5,
          },
        ]
      : []),
  ];
  if (layers.length === 0) return null;
  return (
    <div className="space-y-0.5">
      <DistributionChart label={label} height={height} densities={layers} />
      {beforeCurve && afterCurve && (
        <div className="flex items-center gap-3 text-[9.5px] text-muted-foreground">
          <span className="inline-flex items-center gap-1">
            <svg width={12} height={6} aria-hidden="true">
              <line
                x1={0}
                x2={12}
                y1={3}
                y2={3}
                stroke={cssColor(CHART_COLORS.reference)}
                strokeWidth={1.25}
                strokeDasharray="2.5 1.5"
              />
            </svg>
            before
          </span>
          <span className="inline-flex items-center gap-1">
            <svg width={12} height={6} aria-hidden="true">
              <line
                x1={0}
                x2={12}
                y1={3}
                y2={3}
                stroke={cssColor(CHART_COLORS.intervened)}
                strokeWidth={1.5}
              />
            </svg>
            after
          </span>
        </div>
      )}
    </div>
  );
}

interface ChangedLawVisual {
  readonly key: string;
  readonly name: string;
  readonly kind: ChangeKind;
  readonly transition: string | null;
  readonly beforeCurve: DensityCurve | null;
  readonly afterCurve: DensityCurve | null;
}

function ownedParameterIds(
  entities: ModelEntities,
  selection: EntitySelection,
): readonly ParameterId[] {
  if (selection.kind === "construct") {
    const construct = entities.constructById.get(selection.id);
    return construct ? ownLawUses(construct).map((use) => use.parameterId) : [];
  }
  if (selection.kind === "edge") {
    const edge = entities.edgeById.get(selection.id);
    return edge ? ownLawUses(edge).map((use) => use.parameterId) : [];
  }
  const indicator = entities.indicatorById.get(selection.id);
  return indicator ? ownLawUses(indicator).map((use) => use.parameterId) : [];
}

function changedLawVisuals({
  selection,
  changes,
  before,
  beforeEntities,
  after,
  afterEntities,
}: {
  readonly selection: EntitySelection;
  readonly changes: ModelDiffOutput["changes"];
  readonly before: DynamicalModelSpec;
  readonly beforeEntities: ModelEntities;
  readonly after: DynamicalModelSpec | null;
  readonly afterEntities: ModelEntities;
}): readonly ChangedLawVisual[] {
  const paramIds = [
    ...new Set([
      ...ownedParameterIds(beforeEntities, selection),
      ...ownedParameterIds(afterEntities, selection),
    ]),
  ];
  return paramIds.flatMap((paramId): readonly ChangedLawVisual[] => {
    const beforeParam = before.parameters[paramId];
    const afterParam = after?.parameters[paramId];
    const beforeDistId = beforeParam?.distribution ?? null;
    const afterDistId = afterParam?.distribution ?? null;
    const distChanged =
      (beforeDistId !== null && changes.distributions?.[beforeDistId] !== undefined) ||
      (afterDistId !== null && changes.distributions?.[afterDistId] !== undefined);
    const paramChanged = changes.parameters?.[paramId] !== undefined;
    if (!paramChanged && !distChanged) return [];
    const removed = changes.parameters?.[paramId] === null;
    const kind = changeKind(removed, beforeParam !== undefined);
    const beforeDist = beforeDistId ? before.distributions[beforeDistId] : undefined;
    const afterDist = afterDistId ? after?.distributions[afterDistId] : undefined;
    const beforeText = beforeDistId ? formatDistSummary(beforeDist, before, beforeDistId) : null;
    const afterText = afterDistId ? formatDistSummary(afterDist, after, afterDistId) : null;
    return [
      {
        key: paramId,
        name: humanize(afterParam?.name ?? beforeParam?.name ?? paramId),
        kind,
        transition: formatDistTransition(kind, beforeText, afterText),
        beforeCurve: scalarPriorCurve(beforeDist, before, beforeDistId),
        afterCurve: scalarPriorCurve(afterDist, after, afterDistId),
      },
    ];
  });
}

function findSelectionEquation(
  entities: ModelEntities,
  selection: EntitySelection,
): Equation | null {
  if (selection.kind === "indicator") {
    const indicator = entities.indicatorById.get(selection.id);
    return indicator ? readingLine(entities, indicator).law : null;
  }
  if (!selection.glyph) return null;
  const edge = selection.kind === "edge" ? entities.edgeById.get(selection.id) : undefined;
  const effect =
    selection.kind === "construct"
      ? entities.constructById.get(selection.id)
      : edge && entities.constructById.get(edge.effect.id);
  if (!effect) return null;
  const mechanism = (edge?.mechanisms ?? effect.dynamics).find((m) => m.id === selection.glyph);
  return mechanism ? mechanismEquation(entities, mechanism, effect) : null;
}

function changedFormulaLine(
  selection: EntitySelection,
  beforeEntities: ModelEntities,
  afterEntities: ModelEntities,
): readonly [Equation, Equation] | null {
  const bEq = findSelectionEquation(beforeEntities, selection);
  const aEq = findSelectionEquation(afterEntities, selection);
  if (!bEq || !aEq) return null;
  return JSON.stringify(bEq) === JSON.stringify(aEq) ? null : [bEq, aEq];
}

function directEntityChange(
  context: ScopeContext,
  selection: EntitySelection,
  changes: ModelDiffOutput["changes"],
  before: DynamicalModelSpec,
): { readonly kind: ChangeKind; readonly detail: string | null } | null {
  if (selection.kind === "construct") {
    const patch = changes.constructs?.[selection.id];
    const distId: DistributionId | null =
      context.entities.constructById.get(selection.id)?.distribution ??
      before.constructs[selection.id]?.distribution ??
      null;
    const distPatch = distId ? changes.distributions?.[distId] : undefined;
    if (patch === undefined && distPatch === undefined) return null;
    return {
      kind: changeKind(patch === null, before.constructs[selection.id] !== undefined),
      detail: patch === undefined ? "Trajectory law updated" : summarizePatch(patch),
    };
  }
  if (selection.kind === "edge") {
    const patch = changes.edges?.[selection.id];
    if (patch === undefined) return null;
    return {
      kind: changeKind(patch === null, before.edges[selection.id] !== undefined),
      detail: summarizePatch(patch),
    };
  }
  const owner = context.entities.indicatorOwnerById.get(selection.id);
  const ownerPatch = owner ? changes.constructs?.[owner.id] : undefined;
  if (!owner || ownerPatch === undefined) return null;
  return {
    kind: changeKind(ownerPatch === null, before.constructs[owner.id] !== undefined),
    detail: "Indicator changed under its construct revision",
  };
}

/** Compact diff status badge for DetailsHeader when viewing a changed entity on model_diff. */
export function EntityDiffBadge({
  context,
  selection,
}: {
  readonly context: ScopeContext;
  readonly selection: EntitySelection;
}) {
  const report = context.result?.action === "model_diff" ? context.result.body : null;
  const request = producingCall(context.ticks, context.result?.commit_id)?.record.attempt.request;
  const before = useModelSnapshot(
    context.modelSnapshot.workspace_id,
    request?.action === "model_diff" ? request.input.before_ref : undefined,
    report !== null,
  ).data?.dynamical_model_spec;
  if (!report || !before) return null;
  const direct = directEntityChange(context, selection, report.changes, before);
  const after = context.modelSnapshot.dynamical_model_spec;
  const lawDiffs = changedLawVisuals({
    selection,
    changes: report.changes,
    before,
    beforeEntities: indexModel(before),
    after,
    afterEntities: context.entities,
  });
  const kind: ChangeKind | null = direct?.kind ?? lawDiffs[0]?.kind ?? null;
  if (!kind) return null;
  const badgeStyle: Record<ChangeKind, string> = {
    Added: "bg-success/10 text-success",
    Updated: "bg-warning/15 text-warning-foreground",
    Removed: "bg-destructive/10 text-destructive",
  };
  return (
    <span
      className={`inline-flex items-center rounded-full px-1.5 py-0.5 text-[10px] font-medium ${badgeStyle[kind]}`}
    >
      {kind.toLowerCase()} in diff
    </span>
  );
}

/**
 * Inline before-vs-after diff section on model_diff. Only renders when there is genuine comparison
 * evidence beyond the after spec (updated/removed laws, formula diffs, or updated-entity patches);
 * purely added entities surface their status via EntityDiffBadge in the header without duplicating
 * ParameterLawSections.
 */
export function EntityDiffNotice({
  context,
  selection,
}: {
  readonly context: ScopeContext;
  readonly selection: EntitySelection;
}) {
  const report = context.result?.action === "model_diff" ? context.result.body : null;
  const request = producingCall(context.ticks, context.result?.commit_id)?.record.attempt.request;
  const before = useModelSnapshot(
    context.modelSnapshot.workspace_id,
    request?.action === "model_diff" ? request.input.before_ref : undefined,
    report !== null,
  ).data?.dynamical_model_spec;
  if (!report || !before) return null;
  const after = context.modelSnapshot.dynamical_model_spec;
  const beforeEntities = indexModel(before);
  const direct = directEntityChange(context, selection, report.changes, before);
  const comparisonLaws = changedLawVisuals({
    selection,
    changes: report.changes,
    before,
    beforeEntities,
    after,
    afterEntities: context.entities,
  }).filter((item) => item.kind !== "Added");
  const formulaDiff = changedFormulaLine(selection, beforeEntities, context.entities);
  const hasDirectDiff = direct !== null && direct.kind !== "Added";
  if (!hasDirectDiff && comparisonLaws.length === 0 && !formulaDiff) return null;
  const headlineKind: ChangeKind = hasDirectDiff
    ? direct.kind
    : (comparisonLaws[0]?.kind ?? "Updated");
  const hasPlot = comparisonLaws.some(
    (item) => item.beforeCurve !== null || item.afterCurve !== null,
  );
  return (
    <Section title="Model diff" wide={hasPlot}>
      <Callout tone={CALLOUT_TONE[headlineKind]}>
        <p className="m-0 font-medium">{headlineKind} in this comparison</p>
        {hasDirectDiff && direct.detail && (
          <p className="mt-1 mb-0 text-[10.5px] opacity-90">{direct.detail}</p>
        )}
      </Callout>
      {formulaDiff && (
        <div className="space-y-1 border-t border-border/50 pt-1.5 font-mono text-[10px]">
          <p className="m-0 text-muted-foreground line-through">
            <Phrases equation={formulaDiff[0]} />
          </p>
          <p className="m-0 text-foreground">
            <Phrases equation={formulaDiff[1]} />
          </p>
        </div>
      )}
      {comparisonLaws.map((item) => (
        <div key={item.key} className="space-y-1 border-t border-border/50 pt-1.5">
          <p className="m-0 text-[10.5px] font-medium text-foreground">
            {item.name} <span className="font-normal text-muted-foreground">({item.kind})</span>
          </p>
          {item.transition && (
            <p className="m-0 font-mono text-[10px] text-muted-foreground">{item.transition}</p>
          )}
          <PriorDiffChart
            label={`${item.name}: before and after prior density`}
            beforeCurve={item.beforeCurve}
            afterCurve={item.afterCurve}
            height={58}
          />
        </div>
      ))}
    </Section>
  );
}
