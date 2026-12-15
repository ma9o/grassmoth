import {
  type EmpiricalDistribution,
  type IndicatorEmpiricalProfile,
  type IndicatorId,
  readNumericalArray,
} from "@grassmoth/api-types";
import { curveStepAfter, line } from "d3-shape";
import { Check } from "lucide-react";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { extentOf, linearScale, padDomain } from "@/components/charts/plot-geometry";
import { profileSummary } from "@/components/charts/profile-strip";
import { type PreparedHistoryView, usePreparedHistories } from "@/lib/hooks/use-visuals";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { humanize } from "@/lib/model-asset/selection";
import { formatScaleValue, measurementScale, type ValueScale } from "@/lib/model-asset/value-scale";
import { formatModelDate } from "@/lib/utils/format";
import { Hint, OwnerLink, Section, StatusIcon } from "../scope-primitives";

function observedDateSpan(history: PreparedHistoryView): string {
  const points: (number | null)[] = [];
  for (const [index, value] of history.values.entries()) {
    if (value === null) continue;
    points.push(
      history.times[index] ?? null,
      history.support_start[index] ?? null,
      history.support_end[index] ?? null,
    );
  }
  const span = extentOf(points);
  if (!span) return "—";
  if (span[0] === span[1]) return formatModelDate(span[0], history.time_origin);
  return `${formatModelDate(span[0], history.time_origin)} – ${formatModelDate(span[1], history.time_origin)}`;
}

const ECDF_WIDTH = 152;
const ECDF_HEIGHT = 34;
const ECDF_PAD = 4;
const ECDF_TOP = 2;
const ECDF_BOTTOM = 22;

type EcdfPoint = readonly [number, number];

function empiricalStepPoints(empirical: EmpiricalDistribution): readonly EcdfPoint[] {
  const values = readNumericalArray(empirical.values).values;
  const probabilities = readNumericalArray(empirical.probabilities).values;
  const first = values[0];
  if (first === undefined) return [];
  return [
    [Number(first), 0],
    ...Array.from(
      values,
      (value, index): EcdfPoint => [Number(value), Number(probabilities[index])],
    ),
  ];
}

function empiricalSummary(
  profile: IndicatorEmpiricalProfile | null,
  domain: readonly [number, number],
  scale: ValueScale,
): string {
  if (profile) return profileSummary(profile, scale);
  if (domain[0] === domain[1]) return formatScaleValue(domain[0], scale);
  return `${formatScaleValue(domain[0], scale)}–${formatScaleValue(domain[1], scale)}`;
}

function EmpiricalDistributionCell({
  name,
  empirical,
  profile,
  scale,
}: {
  readonly name: string;
  readonly empirical: EmpiricalDistribution | undefined;
  readonly profile: IndicatorEmpiricalProfile | null;
  readonly scale: ValueScale;
}) {
  const points = empirical ? empiricalStepPoints(empirical) : [];
  const domain = extentOf([
    ...points.map(([value]) => value),
    profile?.min ?? null,
    profile?.max ?? null,
  ]);
  if (!domain) return <span className="text-muted-foreground">—</span>;
  const ink = cssColor(CHART_COLORS.observed);
  const axis = cssColor(CHART_COLORS.axis);
  const grid = cssColor(CHART_COLORS.grid);
  const single = domain[0] === domain[1];
  const x = linearScale(single ? padDomain(domain) : padDomain(domain, 0.03), [
    ECDF_PAD,
    ECDF_WIDTH - ECDF_PAD,
  ]);
  const y = linearScale([0, 1], [ECDF_BOTTOM, ECDF_TOP]);
  const stepPath =
    !single && points.length > 1
      ? (line<EcdfPoint>()
          .x(([value]) => x(value))
          .y(([, probability]) => y(probability))
          .curve(curveStepAfter)(points) ?? "")
      : "";
  const summary = empiricalSummary(profile, domain, scale);
  return (
    <svg
      width={ECDF_WIDTH}
      height={ECDF_HEIGHT}
      viewBox={`0 0 ${ECDF_WIDTH} ${ECDF_HEIGHT}`}
      role="img"
      aria-label={`${name}: empirical distribution (${summary})`}
      className="block overflow-visible"
    >
      <title>{summary}</title>
      <line
        x1={ECDF_PAD}
        x2={ECDF_WIDTH - ECDF_PAD}
        y1={ECDF_TOP}
        y2={ECDF_TOP}
        stroke={grid}
        strokeOpacity={0.45}
      />
      <line
        x1={ECDF_PAD}
        x2={ECDF_WIDTH - ECDF_PAD}
        y1={ECDF_BOTTOM}
        y2={ECDF_BOTTOM}
        stroke={grid}
      />
      {single ? (
        <circle cx={ECDF_WIDTH / 2} cy={(ECDF_TOP + ECDF_BOTTOM) / 2} r={2.2} fill={ink} />
      ) : (
        stepPath && <path d={stepPath} fill="none" stroke={ink} strokeWidth={1.5} />
      )}
      <g fill={axis} fontSize={9} className="font-mono tabular-nums">
        {single ? (
          <text x={ECDF_WIDTH / 2} y={ECDF_HEIGHT - 1} textAnchor="middle">
            {formatScaleValue(domain[0], scale)}
          </text>
        ) : (
          <>
            <text x={ECDF_PAD} y={ECDF_HEIGHT - 1}>
              {formatScaleValue(domain[0], scale)}
            </text>
            <text x={ECDF_WIDTH - ECDF_PAD} y={ECDF_HEIGHT - 1} textAnchor="end">
              {formatScaleValue(domain[1], scale)}
            </text>
          </>
        )}
      </g>
    </svg>
  );
}

type PanelVariable = NonNullable<ScopeContext["modelSnapshot"]["metadata"]>["variables"][number];

function PreparedPanelRow({
  context,
  variable,
  history,
  showConstruct,
}: {
  readonly context: ScopeContext;
  readonly variable: PanelVariable;
  readonly history: PreparedHistoryView | undefined;
  readonly showConstruct: boolean;
}) {
  const owner = context.entities.indicatorOwnerById.get(variable.id);
  const audit = context.modelSnapshot.profile?.indicators[variable.id];
  const summary = audit?.profile ?? null;
  const scale = measurementScale(variable.measurement);
  const issues =
    audit?.findings.filter(
      (finding) => finding.kind === "not_evaluated" || finding.outcome === "failed",
    ) ?? [];
  const failedCount = issues.filter(
    (finding) => finding.kind === "evaluated" && finding.outcome === "failed",
  ).length;
  return (
    <tr>
      <td className="py-1.5 pr-3 whitespace-nowrap">
        <OwnerLink onClick={() => context.select({ kind: "indicator", id: variable.id })}>
          {humanize(variable.name)}
        </OwnerLink>
      </td>
      {showConstruct && (
        <td className="py-1.5 pr-3 whitespace-nowrap text-muted-foreground">
          {owner ? humanize(owner.name) : "—"}
        </td>
      )}
      <td className="py-1.5 pr-3 text-right font-mono text-[10.5px] tabular-nums">
        {summary ? summary.n_obs.toLocaleString() : "—"}
      </td>
      <td className="py-1.5 pr-3 text-[10.5px] whitespace-nowrap tabular-nums text-muted-foreground">
        {history ? observedDateSpan(history) : "—"}
      </td>
      <td className="py-1.5 pr-4 align-middle">
        <EmpiricalDistributionCell
          name={humanize(variable.name)}
          empirical={history?.empirical}
          profile={summary}
          scale={scale}
        />
      </td>
      <td className="py-1.5">
        {issues.length === 0 ? (
          <span className="inline-flex items-center gap-1 text-[10.5px] text-success">
            <Check className="size-3.5 shrink-0" aria-hidden="true" />
            {audit ? `${audit.findings.length} passed` : "ok"}
          </span>
        ) : (
          <span className="inline-flex items-start gap-1.5 text-[10.5px] text-warning-foreground">
            <StatusIcon status={failedCount > 0 ? "failed" : "not_evaluated"} />
            <span>{issues.map((item) => humanize(item.code)).join(", ")}</span>
          </span>
        )}
      </td>
    </tr>
  );
}

/** Per-indicator prepared observations table with exact step-function ECDFs and audit findings. */
export function PreparedPanelTable({
  context,
  indicatorIds,
  showConstruct = true,
  title = "Prepared panel",
  emptyText = "No observations prepared.",
}: {
  readonly context: ScopeContext;
  readonly indicatorIds?: readonly IndicatorId[];
  readonly showConstruct?: boolean;
  readonly title?: string;
  readonly emptyText?: string;
}) {
  const { metadata } = context.modelSnapshot;
  const histories = usePreparedHistories(context.modelSnapshot, metadata !== null).data;
  const allowed = indicatorIds ? new Set(indicatorIds) : null;
  const allVariables = metadata?.variables ?? [];
  const variables = allowed
    ? allVariables.filter((variable) => allowed.has(variable.id))
    : allVariables;
  return (
    <Section title={title} full={variables.length > 0}>
      {variables.length === 0 ? (
        <Hint>{emptyText}</Hint>
      ) : (
        <table className="w-full border-collapse text-left text-[11px]">
          <thead>
            <tr className="border-b border-border/70 text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
              <th className="py-1 pr-3 font-semibold">Indicator</th>
              {showConstruct && <th className="py-1 pr-3 font-semibold">Construct</th>}
              <th className="py-1 pr-3 text-right font-semibold">n</th>
              <th className="py-1 pr-3 font-semibold">Span</th>
              <th className="py-1 pr-4 font-semibold whitespace-nowrap">Empirical distribution</th>
              <th className="py-1 font-semibold">Audit</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border/50">
            {variables.map((variable) => (
              <PreparedPanelRow
                key={variable.id}
                context={context}
                variable={variable}
                history={histories?.get(variable.id)}
                showConstruct={showConstruct}
              />
            ))}
          </tbody>
        </table>
      )}
    </Section>
  );
}

/**
 * Panel-level summary on prepare_data: dataset findings and a scannable per-indicator audit table.
 * The graph shows each indicator's calendar-time series at a glance; clicking any row or graph node
 * opens that indicator's full-resolution observations and extraction recipe.
 */
export function PreparedObservations({ context }: { readonly context: ScopeContext }) {
  const { metadata, profile } = context.modelSnapshot;
  if (!metadata) return <Hint>No observation panel recorded.</Hint>;
  return (
    <>
      <PreparedPanelTable context={context} />
      {profile && profile.findings.length > 0 && (
        <Section title="Dataset findings">
          {profile.findings.map((finding) => (
            <div key={finding.code} className="flex gap-2">
              <StatusIcon
                status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"}
              />
              <Hint issue={finding.kind === "evaluated" && finding.outcome === "failed"}>
                {finding.kind === "evaluated" ? finding.evidence : finding.detail}
              </Hint>
            </div>
          ))}
        </Section>
      )}
    </>
  );
}
