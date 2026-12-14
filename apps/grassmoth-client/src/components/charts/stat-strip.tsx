"use client";

import type { IndicatorId, PPCTestStat } from "@grassmoth/api-types";
import { formatNumber, formatSignificant } from "@/lib/utils/format";
import { CHART_COLORS } from "./chart-tokens";
import { DistributionChart } from "./distribution-chart";

export interface SummaryStatData {
  readonly indicator_id: IndicatorId;
  readonly stat_name: PPCTestStat["stat_name"];
  readonly observed_value: number | null;
  readonly rep_values: readonly number[];
  readonly frame: readonly [number, number] | null;
}

/** One check statistic: every replicated value as a dot against the observed value. */
export function StatStrip({
  stat,
  height = 30,
}: {
  readonly stat: PPCTestStat;
  readonly height?: number;
}) {
  return (
    <div className="min-w-0 space-y-0.5">
      <DistributionChart
        compact
        label={`${stat.stat_name}: ${stat.rep_values.length} replicated values against the observed ${formatSignificant(stat.observed_value)}`}
        height={height}
        dots={[
          {
            key: "replicated",
            label: "Replicated",
            color: CHART_COLORS.replicate,
            values: stat.rep_values,
          },
        ]}
        marks={[
          {
            key: "observed",
            label: "Observed",
            value: stat.observed_value,
            color: CHART_COLORS.observed,
          },
        ]}
        frame={stat.frame}
      />
      <p className="m-0 whitespace-nowrap font-mono text-[9.5px] tabular-nums text-muted-foreground">
        obs {formatSignificant(stat.observed_value)} · p{" "}
        {stat.p_value == null ? "—" : formatNumber(stat.p_value, 2)}
      </p>
    </div>
  );
}

/** Summary strip for variables whose PPC p-values were skipped (e.g. schedule or support mismatch). */
export function SummaryStatStrip({
  stat,
  height = 30,
}: {
  readonly stat: SummaryStatData;
  readonly height?: number;
}) {
  return (
    <div className="min-w-0 space-y-0.5">
      <DistributionChart
        compact
        label={`${stat.stat_name}: ${stat.rep_values.length} replicated values${
          stat.observed_value == null
            ? ""
            : ` against observed ${formatSignificant(stat.observed_value)}`
        }`}
        height={height}
        dots={[
          {
            key: "replicated",
            label: "Replicated",
            color: CHART_COLORS.replicate,
            values: stat.rep_values,
          },
        ]}
        marks={
          stat.observed_value == null
            ? []
            : [
                {
                  key: "observed",
                  label: "Observed",
                  value: stat.observed_value,
                  color: CHART_COLORS.observed,
                },
              ]
        }
        frame={stat.frame}
      />
      <p className="m-0 whitespace-nowrap font-mono text-[9.5px] tabular-nums text-muted-foreground">
        {stat.observed_value == null ? "rep only" : `obs ${formatSignificant(stat.observed_value)}`}
      </p>
    </div>
  );
}
