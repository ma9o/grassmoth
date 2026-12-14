import type {
  DataStatisticComparison,
  ObservationSpec,
  PosteriorPredictiveChecks,
} from "@grassmoth/api-types";
import { CHART_COLORS, chainColor, cssColor } from "@/components/charts/chart-tokens";
import { DistributionChart } from "@/components/charts/distribution-chart";
import { extentOf } from "@/components/charts/plot-geometry";
import { StatStrip } from "@/components/charts/stat-strip";
import type { DataVariableView } from "@/lib/model-asset/data-comparison";
import { humanize } from "@/lib/model-asset/selection";
import { formatModelDate, formatSignificant } from "@/lib/utils/format";
import { KeyValue, Section } from "../scope-primitives";

function formatSideSummary(values: readonly number[]): string {
  const span = extentOf(values);
  if (!span) return "—";
  return span[0] === span[1]
    ? formatSignificant(span[0])
    : `${formatSignificant(span[0])}–${formatSignificant(span[1])}`;
}

function singleSideSeries(
  single: number,
  many: readonly number[],
  side: "left" | "right",
  predictive: boolean,
) {
  const manyKey = side === "left" ? "right" : "left";
  const manyName = side === "left" ? "Right" : "Left";
  const singleName = side === "left" ? "Left" : "Right";
  const manyChain = chainColor(side === "left" ? 1 : 0);
  const singleChain = chainColor(side === "left" ? 0 : 1);
  return {
    dots: [
      {
        key: manyKey,
        label: predictive ? "Replicates" : manyName,
        color: predictive ? CHART_COLORS.replicate : manyChain,
        values: many,
      },
    ],
    marks: [
      {
        key: side,
        label: predictive ? "Observed" : singleName,
        color: predictive ? CHART_COLORS.observed : singleChain,
        value: single,
      },
    ],
  };
}

function statisticSeries(left: readonly number[], right: readonly number[], predictive: boolean) {
  if (left.length === 1 && right.length > 1 && left[0] !== undefined) {
    return singleSideSeries(left[0], right, "left", predictive);
  }
  if (right.length === 1 && left.length > 1 && right[0] !== undefined) {
    return singleSideSeries(right[0], left, "right", predictive);
  }
  return {
    dots: [
      { key: "left", label: "Left", color: chainColor(0), values: left },
      { key: "right", label: "Right", color: chainColor(1), values: right },
    ],
    marks: [],
  };
}

function UnifiedStatisticRow({
  statistic,
  predictive,
}: {
  readonly statistic: DataStatisticComparison;
  readonly predictive: boolean;
}) {
  const left = statistic.left.flatMap((value) => (value === null ? [] : [value]));
  const right = statistic.right.flatMap((value) => (value === null ? [] : [value]));
  const frame = extentOf([...left, ...right]);
  if (!frame) return null;
  const level = statistic.statistic === "proportion" ? ` ${statistic.level}` : "";
  const name = `${humanize(statistic.statistic)}${level}`;
  const series = statisticSeries(left, right, predictive);
  return (
    <div className="space-y-0.5">
      <div className="flex items-baseline justify-between gap-2 text-[10.5px]">
        <span className="font-medium text-foreground">{name}</span>
        <span className="font-mono text-[10px] tabular-nums text-muted-foreground">
          {formatSideSummary(left)} vs {formatSideSummary(right)}
        </span>
      </div>
      <DistributionChart
        compact
        height={24}
        label={`${name}: left vs right comparison`}
        dots={series.dots}
        marks={series.marks}
        frame={frame}
      />
    </div>
  );
}

function isCountStatistic(stat: DataStatisticComparison): boolean {
  return stat.statistic === "observed_count" || stat.statistic === "missing_count";
}

function variesAcrossHistories(stat: DataStatisticComparison): boolean {
  const left = extentOf(stat.left);
  const right = extentOf(stat.right);
  return (left !== null && left[0] !== left[1]) || (right !== null && right[0] !== right[1]);
}

/** Single unified test-statistics section for a compared indicator (never repeats PPC stats). */
export function VariableStatisticsSection({
  variable,
  checks,
}: {
  readonly variable: DataVariableView;
  readonly checks: PosteriorPredictiveChecks | null;
}) {
  const ppcNames = new Set<string>(checks?.test_stats.map((stat) => stat.stat_name));
  const remaining = variable.statistics.filter((stat) => !ppcNames.has(stat.statistic));
  const counts = remaining.filter((stat) => isCountStatistic(stat) && !variesAcrossHistories(stat));
  const continuous = remaining.filter(
    (stat) => !isCountStatistic(stat) || variesAcrossHistories(stat),
  );
  const hasPpcStats = (checks?.test_stats.length ?? 0) > 0;
  if (!hasPpcStats && counts.length === 0 && continuous.length === 0) return null;
  const predictive = variable.predictive !== null;
  return (
    <Section title="Test statistics" wide>
      {hasPpcStats && checks && (
        <div className="grid grid-cols-2 gap-x-3 gap-y-2.5">
          {checks.test_stats.map((stat) => (
            <div key={stat.stat_name} className="space-y-0.5">
              <p className="m-0 text-[10.5px] font-medium text-foreground">T({stat.stat_name})</p>
              <StatStrip stat={stat} height={26} />
            </div>
          ))}
        </div>
      )}
      {continuous.length > 0 && (
        <div className="space-y-2">
          {continuous.map((stat) => (
            <UnifiedStatisticRow
              key={`${stat.statistic}-${stat.statistic === "proportion" ? stat.level : ""}`}
              statistic={stat}
              predictive={predictive}
            />
          ))}
        </div>
      )}
      {counts.length > 0 && (
        <div className="border-t border-border/50 pt-1.5">
          <KeyValue
            rows={counts.map((stat) => {
              const left = stat.left.flatMap((v) => (v === null ? [] : [v]));
              const right = stat.right.flatMap((v) => (v === null ? [] : [v]));
              return [
                humanize(stat.statistic),
                `${formatSideSummary(left)} vs ${formatSideSummary(right)}`,
              ];
            })}
          />
        </div>
      )}
    </Section>
  );
}

export function PointChangesSection({
  variable,
  definition,
}: {
  readonly variable: DataVariableView;
  readonly definition: ObservationSpec<string | null> | undefined;
}) {
  if (variable.changes.length === 0) return null;
  return (
    <Section title="Point changes" wide>
      <table
        className="w-full text-left text-[10px]"
        aria-label={`${definition?.name ?? variable.indicator_id}: point changes`}
      >
        <thead>
          <tr>
            <th>Anchor / change</th>
            <th>Left</th>
            <th>Right</th>
          </tr>
        </thead>
        <tbody>
          {variable.changes.map((change) => {
            const anchor =
              change.kind === "removed" ? change.before.anchor_time : change.after.anchor_time;
            return (
              <tr key={anchor}>
                <th className="font-normal" style={{ color: cssColor(CHART_COLORS[change.kind]) }}>
                  <time dateTime={anchor} title={anchor}>
                    {formatModelDate(0, anchor)}
                  </time>
                  <br />
                  {change.kind}
                </th>
                {(
                  [
                    ["left", change.kind === "added" ? null : change.before],
                    ["right", change.kind === "removed" ? null : change.after],
                  ] as const
                ).map(([side, point]) => (
                  <td key={side} className="break-all align-top">
                    {point ? (
                      <>
                        {point.value ?? "Missing"}
                        {point.support_start && point.support_end && (
                          <>
                            <br />
                            {formatModelDate(0, point.support_start)} —{" "}
                            {formatModelDate(0, point.support_end)}
                          </>
                        )}
                      </>
                    ) : (
                      "Absent"
                    )}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </Section>
  );
}
