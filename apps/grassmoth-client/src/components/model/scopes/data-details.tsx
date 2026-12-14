import type {
  IndicatorId,
  ObservationSpec,
  PosteriorPredictiveChecks,
  PPCTestStat,
} from "@grassmoth/api-types";
import { PPCWarningsTable } from "@/components/analysis-widgets/posterior/ppc-warnings-table";
import { ChartFigure } from "@/components/charts/chart-figure";
import { CHART_COLORS, chainColor, cssColor } from "@/components/charts/chart-tokens";
import { DistributionChart } from "@/components/charts/distribution-chart";
import { DrawsChart } from "@/components/charts/draws-chart";
import { extentOf } from "@/components/charts/plot-geometry";
import { dataComparisonChart } from "@/components/charts/series-adapters";
import type { SummaryStatData } from "@/components/charts/stat-strip";
import type { DataComparisonView, DataVariableView } from "@/lib/model-asset/data-comparison";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { type EntitySelection, humanize } from "@/lib/model-asset/selection";
import { formatNumber, formatSignificant } from "@/lib/utils/format";
import { Hint, OwnerLink, Section, StatusIcon } from "../scope-primitives";
import { PointChangesSection, VariableStatisticsSection } from "./data-comparison-stats";

function comparisonEvaluation(variable: DataVariableView) {
  return variable.predictive?.evaluation ?? null;
}

function variableDefinition(
  variable: DataVariableView,
): ObservationSpec<string | null> | undefined {
  return [...variable.left, ...variable.right].flatMap((history) => history?.variable ?? []).at(0);
}

function variableFindingsText(variable: DataVariableView): readonly string[] {
  const evaluation = comparisonEvaluation(variable);
  const direct = variable.findings
    .filter((finding) => finding.kind === "not_evaluated" || finding.outcome === "failed")
    .map((finding) => (finding.kind === "evaluated" ? finding.evidence : finding.detail));
  return evaluation && "kind" in evaluation ? [...direct, evaluation.detail] : direct;
}

function HistoryLegend({ variable }: { readonly variable: DataVariableView }) {
  const isPredictive = variable.predictive !== null;
  const hasChanges = variable.changes.length > 0;
  return (
    <span className="inline-flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-[10px] text-muted-foreground">
      {isPredictive ? (
        <>
          <span className="inline-flex items-center gap-1">
            <span
              aria-hidden="true"
              className="size-1.5 rounded-full"
              style={{ background: cssColor(CHART_COLORS.observed) }}
            />
            Observed
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              aria-hidden="true"
              className="h-0.5 w-2.5 rounded-full"
              style={{ background: cssColor(CHART_COLORS.replicate) }}
            />
            Replicates
          </span>
        </>
      ) : (
        <>
          <span className="inline-flex items-center gap-1">
            <span
              aria-hidden="true"
              className="h-0.5 w-2.5 rounded-full"
              style={{ background: cssColor(chainColor(0)) }}
            />
            Left
          </span>
          <span className="inline-flex items-center gap-1">
            <span
              aria-hidden="true"
              className="h-0.5 w-2.5 rounded-full"
              style={{ background: cssColor(chainColor(1)) }}
            />
            Right
          </span>
        </>
      )}
      {hasChanges && (
        <span className="inline-flex items-center gap-1.5">
          <span style={{ color: cssColor(CHART_COLORS.added) }}>added</span>
          <span style={{ color: cssColor(CHART_COLORS.removed) }}>removed</span>
          <span style={{ color: cssColor(CHART_COLORS.revised) }}>revised</span>
        </span>
      )}
    </span>
  );
}

function ChecksList({ checks }: { readonly checks: PosteriorPredictiveChecks }) {
  if (checks.findings.length === 0) return null;
  return (
    <div className="space-y-1 border-t border-border/50 pt-1.5 text-[11px]">
      {checks.findings.map((finding) => (
        <div key={finding.code} className="flex items-start gap-1.5">
          <StatusIcon status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"} />
          <div className="min-w-0 leading-snug">
            <span className="font-medium text-foreground">{humanize(finding.code)}</span>
            {finding.kind === "evaluated" ? (
              <>
                <span className="ml-1.5 font-mono text-[10.5px] text-foreground/90">
                  {formatNumber(finding.evidence.value)}
                </span>
                <p className="m-0 text-[10.5px] text-muted-foreground">{finding.evidence.note}</p>
              </>
            ) : (
              <p className="m-0 text-[10.5px] text-muted-foreground">{finding.detail}</p>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

/** Entity-scoped deep dive for one compared indicator: zoomable history, checks, unified stats, and changes. */
function VariableComparison({ variable }: { readonly variable: DataVariableView }) {
  const definition = variableDefinition(variable);
  const evaluation = comparisonEvaluation(variable);
  const checks = evaluation && !("kind" in evaluation) ? evaluation : null;
  const chart = dataComparisonChart(variable);
  const span = extentOf(chart.times);
  const findings = variableFindingsText(variable);
  return (
    <>
      <Section title={humanize(definition?.name ?? variable.indicator_id)} wide>
        <ChartFigure
          title="Every saved history"
          legend={<HistoryLegend variable={variable} />}
          height={152}
          {...(span ? { timeline: { domain: span, origin: chart.timeOrigin } } : {})}
        >
          {(view) => <DrawsChart {...chart} height={view.height} timeWindow={view.timeWindow} />}
        </ChartFigure>
        {findings.map((reason) => (
          <Hint key={reason} issue>
            {reason}
          </Hint>
        ))}
        {checks && <ChecksList checks={checks} />}
      </Section>
      <VariableStatisticsSection variable={variable} checks={checks} />
      <PointChangesSection variable={variable} definition={definition} />
    </>
  );
}

const SUMMARY_STAT_NAMES: readonly PPCTestStat["stat_name"][] = ["mean", "sd", "min", "max"];

function summaryStatName(name: string): PPCTestStat["stat_name"] | undefined {
  return SUMMARY_STAT_NAMES.find((item) => item === name);
}

function fallbackSummaryStats(
  report: DataComparisonView,
  ppcStats: readonly PPCTestStat[],
): readonly SummaryStatData[] {
  const covered = new Set(ppcStats.map((stat) => `${stat.indicator_id}:${stat.stat_name}`));
  return report.variables.flatMap((variable) => {
    const refSide = variable.predictive?.reference_side ?? "left";
    return variable.statistics.flatMap((stat): readonly SummaryStatData[] => {
      const statName = summaryStatName(stat.statistic);
      if (!statName) return [];
      if (covered.has(`${variable.indicator_id}:${statName}`)) return [];
      const obsSide = refSide === "left" ? stat.left : stat.right;
      const repSide = refSide === "left" ? stat.right : stat.left;
      const obsValues = obsSide.flatMap((value) => (value === null ? [] : [value]));
      const repValues = repSide.flatMap((value) => (value === null ? [] : [value]));
      if (repValues.length === 0) return [];
      return [
        {
          indicator_id: variable.indicator_id,
          stat_name: statName,
          observed_value: obsValues.at(0) ?? null,
          rep_values: repValues,
          frame: extentOf([...obsValues, ...repValues]),
        },
      ];
    });
  });
}

function NonPredictiveStatCell({
  variable,
  statName,
}: {
  readonly variable: DataVariableView;
  readonly statName: PPCTestStat["stat_name"];
}) {
  const stat = variable.statistics.find((item) => item.statistic === statName);
  if (!stat) return <span className="text-xs text-muted-foreground">—</span>;
  const left = stat.left.flatMap((v) => (v === null ? [] : [v]));
  const right = stat.right.flatMap((v) => (v === null ? [] : [v]));
  const frame = extentOf([...left, ...right]);
  if (!frame) return <span className="text-xs text-muted-foreground">—</span>;
  const labelSide = (values: readonly number[]) => {
    const span = extentOf(values);
    if (!span) return "—";
    return span[0] === span[1]
      ? formatSignificant(span[0])
      : `${formatSignificant(span[0])}–${formatSignificant(span[1])}`;
  };
  return (
    <div className="min-w-28 pr-2 space-y-0.5">
      <DistributionChart
        compact
        height={22}
        label={`${statName}: left vs right`}
        dots={[
          { key: "left", label: "Left", color: chainColor(0), values: left },
          { key: "right", label: "Right", color: chainColor(1), values: right },
        ]}
        frame={frame}
      />
      <p className="m-0 whitespace-nowrap font-mono text-[9.5px] tabular-nums text-muted-foreground">
        {labelSide(left)} vs {labelSide(right)}
      </p>
    </div>
  );
}

/** Model-wide summary matrix across all compared variables; clicking any row opens that indicator's deep dive. */
function DataComparisonSummary({
  context,
  report,
}: {
  readonly context: ScopeContext;
  readonly report: DataComparisonView;
}) {
  const indicators = report.variables.flatMap((variable) => {
    const def = variableDefinition(variable);
    return def ? [def] : [];
  });
  const evaluations = report.variables.map((variable) => {
    const evaluation = comparisonEvaluation(variable);
    return evaluation && !("kind" in evaluation) ? evaluation : null;
  });
  const hasPredictive = evaluations.some((item) => item !== null);
  const notes = new Map<IndicatorId, readonly string[]>(
    report.variables.map((variable) => [variable.indicator_id, variableFindingsText(variable)]),
  );
  if (hasPredictive) {
    const testStats = evaluations.flatMap((item) => item?.test_stats ?? []);
    const fallbackStats = fallbackSummaryStats(report, testStats);
    return (
      <Section title="Comparison summary" full>
        <PPCWarningsTable
          indicators={indicators}
          indicatorIds={report.variables.map((variable) => variable.indicator_id)}
          warnings={evaluations.flatMap((item) => item?.findings ?? [])}
          testStats={testStats}
          fallbackStats={fallbackStats}
          overlays={evaluations.flatMap((item) => item?.overlays ?? [])}
          notes={notes}
          onSelect={(id) => context.select({ kind: "indicator", id })}
          showOverlay={false}
        />
      </Section>
    );
  }
  return (
    <Section title="Comparison summary" full>
      <table className="w-full border-collapse text-left text-[11px]">
        <thead>
          <tr className="border-b border-border/70 text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
            <th className="py-1 pr-3 font-semibold">Variable</th>
            <th className="py-1 pr-3 font-semibold">Point changes</th>
            {SUMMARY_STAT_NAMES.map((statName) => (
              <th key={statName} className="py-1 pr-2 font-semibold">
                T({statName})
              </th>
            ))}
            <th className="py-1 font-semibold">Findings</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border/50">
          {report.variables.map((variable) => {
            const def = variableDefinition(variable);
            const added = variable.changes.filter((c) => c.kind === "added").length;
            const removed = variable.changes.filter((c) => c.kind === "removed").length;
            const revised = variable.changes.filter((c) => c.kind === "revised").length;
            const changeParts = [
              added > 0 ? `+${added} added` : null,
              removed > 0 ? `−${removed} removed` : null,
              revised > 0 ? `~${revised} revised` : null,
            ].flatMap((part) => (part ? [part] : []));
            const issues = notes.get(variable.indicator_id) ?? [];
            return (
              <tr key={variable.indicator_id}>
                <td className="py-1.5 pr-3 whitespace-nowrap">
                  <OwnerLink
                    onClick={() => context.select({ kind: "indicator", id: variable.indicator_id })}
                  >
                    {humanize(def?.name ?? variable.indicator_id)}
                  </OwnerLink>
                </td>
                <td className="py-1.5 pr-3 font-mono text-[10.5px] whitespace-nowrap text-muted-foreground">
                  {changeParts.length > 0 ? changeParts.join(" · ") : "None"}
                </td>
                {SUMMARY_STAT_NAMES.map((statName) => (
                  <td key={statName} className="py-1.5 align-middle">
                    <NonPredictiveStatCell variable={variable} statName={statName} />
                  </td>
                ))}
                <td className="py-1.5 text-[10.5px] text-warning-foreground">
                  {issues.length > 0 ? issues.join("; ") : "—"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </Section>
  );
}

export function DataComparisonEvidence({
  context,
  report,
  selection,
}: {
  readonly context: ScopeContext;
  readonly report: DataComparisonView;
  readonly selection: EntitySelection | null;
}) {
  if (selection === null) {
    return report.variables.length === 0 ? (
      <Hint>No compared variables in this report.</Hint>
    ) : (
      <DataComparisonSummary context={context} report={report} />
    );
  }
  const variables = report.variables.filter(
    (variable) =>
      (selection.kind === "indicator" && selection.id === variable.indicator_id) ||
      (selection.kind === "construct" &&
        context.entities.indicatorOwnerById.get(variable.indicator_id)?.id === selection.id),
  );
  if (variables.length === 0) return <Hint>No observation comparison for this part.</Hint>;
  return variables.map((variable) => (
    <VariableComparison key={variable.indicator_id} variable={variable} />
  ));
}
