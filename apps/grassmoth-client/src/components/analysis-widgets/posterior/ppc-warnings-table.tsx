"use client";

import type {
  IndicatorId,
  ObservationSpec,
  PosteriorPredictiveChecks,
  PPCOverlay,
  PPCTestStat,
} from "@grassmoth/api-types";
import { type ColumnDef, createColumnHelper } from "@tanstack/react-table";
import { useMemo } from "react";
import { DrawsChart } from "@/components/charts/draws-chart";
import { overlayChart } from "@/components/charts/series-adapters";
import { StatStrip, type SummaryStatData, SummaryStatStrip } from "@/components/charts/stat-strip";
import { OwnerLink, StatusIcon } from "@/components/model/scope-primitives";
import { HeaderWithTooltip, InfoTable } from "@/components/ui/info-table";
import { humanize } from "@/lib/model-asset/selection";
import { formatNumber } from "@/lib/utils/format";

// ── Row type (one per variable) ──────────────────────────

type PPCWarning = PosteriorPredictiveChecks["findings"][number];
type CheckType = "calibration" | "autocorrelation" | "variance";
type StatName = PPCTestStat["stat_name"];

interface PPCVariableRow {
  readonly id: IndicatorId;
  readonly variable: string;
  readonly checks: Readonly<Partial<Record<string, PPCWarning>>>;
  readonly testStats: Readonly<Partial<Record<StatName, PPCTestStat>>>;
  readonly fallbackStats: Readonly<Partial<Record<StatName, SummaryStatData>>>;
  readonly overlay?: PPCOverlay;
  readonly notes: readonly string[];
}

interface BuildRowsOptions {
  readonly warnings: readonly PPCWarning[];
  readonly testStats: readonly PPCTestStat[];
  readonly fallbackStats: readonly SummaryStatData[] | undefined;
  readonly overlays: readonly PPCOverlay[];
  readonly indicators: readonly Pick<ObservationSpec<string | null>, "id" | "name">[];
  readonly indicatorIds: readonly IndicatorId[] | undefined;
  readonly notesById: ReadonlyMap<IndicatorId, readonly string[]> | undefined;
}

function buildRows({
  warnings,
  testStats,
  fallbackStats,
  overlays,
  indicators,
  indicatorIds,
  notesById,
}: BuildRowsOptions): PPCVariableRow[] {
  const map = new Map<
    IndicatorId,
    {
      id: IndicatorId;
      checks: Partial<Record<string, PPCWarning>>;
      testStats: Partial<Record<StatName, PPCTestStat>>;
      fallbackStats: Partial<Record<StatName, SummaryStatData>>;
      overlay?: PPCOverlay;
    }
  >();
  const getOrCreate = (id: IndicatorId) => {
    let row = map.get(id);
    if (!row) {
      row = { id, checks: {}, testStats: {}, fallbackStats: {} };
      map.set(id, row);
    }
    return row;
  };
  for (const id of indicatorIds ?? []) getOrCreate(id);
  for (const w of warnings) getOrCreate(w.subject.target.id).checks[w.code] = w;
  for (const ts of testStats) getOrCreate(ts.indicator_id).testStats[ts.stat_name] = ts;
  for (const fb of fallbackStats ?? []) {
    getOrCreate(fb.indicator_id).fallbackStats[fb.stat_name] = fb;
  }
  for (const ov of overlays) getOrCreate(ov.indicator_id).overlay = ov;
  const definitions = new Map<string, Pick<ObservationSpec<string | null>, "id" | "name">>(
    indicators.map((indicator) => [indicator.id, indicator]),
  );
  return [...map.values()].map((row) => ({
    ...row,
    variable: humanize(definitions.get(row.id)?.name ?? row.id),
    notes: notesById?.get(row.id) ?? [],
  }));
}

// ── Overlay: observations over saved predictive replicates ─

function OverlayCell({
  overlay,
  variable,
}: {
  readonly overlay?: PPCOverlay;
  readonly variable: string;
}) {
  if (!overlay) return <span className="text-xs text-muted-foreground">—</span>;
  return (
    <div className="w-60">
      <DrawsChart
        {...overlayChart(overlay, `${variable}: observations over saved predictive replicates`)}
        height={72}
        compact
      />
    </div>
  );
}

function StatCell({
  stat,
  fallback,
}: {
  readonly stat?: PPCTestStat;
  readonly fallback?: SummaryStatData;
}) {
  if (stat) {
    return (
      <div className="min-w-32 pr-2">
        <StatStrip stat={stat} height={26} />
      </div>
    );
  }
  if (fallback) {
    return (
      <div className="min-w-32 pr-2">
        <SummaryStatStrip stat={fallback} height={26} />
      </div>
    );
  }
  return <span className="text-xs text-muted-foreground">—</span>;
}

// ── Table columns ────────────────────────────────────────

const col = createColumnHelper<PPCVariableRow>();

const CHECK_TYPES: CheckType[] = ["calibration", "autocorrelation", "variance"];
const STAT_NAMES: StatName[] = ["mean", "sd", "min", "max"];

const CHECK_TOOLTIPS: Record<CheckType, string> = {
  calibration:
    "Fraction of observed timepoints falling within the 95% predictive interval. Expected ~0.95.",
  autocorrelation:
    "Lag-1 autocorrelation of residuals (observed minus predicted mean). High values suggest missing dynamics.",
  variance: "Ratio of predictive std to observed std. Values far from 1 indicate scale misfit.",
};

const STAT_TOOLTIPS: Record<StatName, string> = {
  mean: "Compares observed mean to distribution of replicated means. Vertical line is T(y).",
  sd: "Compares observed std dev to distribution of replicated std devs.",
  min: "Compares observed minimum to distribution of replicated minima.",
  max: "Compares observed maximum to distribution of replicated maxima.",
};

function buildColumns(
  showOverlay: boolean,
  showNotes: boolean,
  onSelect: ((id: IndicatorId) => void) | undefined,
): ColumnDef<PPCVariableRow>[] {
  const result: ColumnDef<PPCVariableRow>[] = [
    col.display({
      id: "variable",
      header: "Variable",
      cell: ({ row }) =>
        onSelect ? (
          <OwnerLink onClick={() => onSelect(row.original.id)}>{row.original.variable}</OwnerLink>
        ) : (
          <span className="font-medium text-xs">{row.original.variable}</span>
        ),
    }),
  ];
  if (showOverlay) {
    result.push(
      col.display({
        id: "overlay",
        header: () => (
          <HeaderWithTooltip
            label="y vs y_rep"
            tooltip="Observations (dark dots) over every retained predictive replicate, on the time axis."
          />
        ),
        cell: ({ row }) => (
          <OverlayCell
            variable={row.original.variable}
            {...(row.original.overlay === undefined ? {} : { overlay: row.original.overlay })}
          />
        ),
      }),
    );
  }
  for (const ct of CHECK_TYPES) {
    result.push(
      col.display({
        id: ct,
        header: () => (
          <HeaderWithTooltip
            label={ct === "autocorrelation" ? "Autocorr" : ct.charAt(0).toUpperCase() + ct.slice(1)}
            tooltip={CHECK_TOOLTIPS[ct]}
          />
        ),
        cell: ({ row }) => {
          const warning = row.original.checks[ct];
          if (!warning) return <span className="text-xs text-muted-foreground">—</span>;
          return (
            <span
              className="inline-flex items-center gap-1 whitespace-nowrap font-mono text-[11px]"
              title={warning.kind === "evaluated" ? warning.evidence.note : warning.detail}
            >
              <StatusIcon
                status={warning.kind === "evaluated" ? warning.outcome : "not_evaluated"}
              />
              {warning.kind === "evaluated" ? formatNumber(warning.evidence.value) : "n/a"}
            </span>
          );
        },
      }),
    );
  }
  for (const sn of STAT_NAMES) {
    result.push(
      col.display({
        id: `t_${sn}`,
        header: () => <HeaderWithTooltip label={`T(${sn})`} tooltip={STAT_TOOLTIPS[sn]} />,
        cell: ({ row }) => {
          const stat = row.original.testStats[sn];
          const fallback = row.original.fallbackStats[sn];
          return (
            <StatCell
              {...(stat === undefined ? {} : { stat })}
              {...(fallback === undefined ? {} : { fallback })}
            />
          );
        },
      }),
    );
  }
  if (showNotes) {
    result.push(
      col.display({
        id: "notes",
        header: "Findings",
        cell: ({ row }) =>
          row.original.notes.length === 0 ? (
            <span className="text-xs text-muted-foreground">—</span>
          ) : (
            <div className="min-w-48 max-w-64 space-y-0.5 text-[10.5px] leading-snug whitespace-normal break-words text-warning-foreground">
              {row.original.notes.map((note) => (
                <p key={note} className="m-0">
                  {note}
                </p>
              ))}
            </div>
          ),
      }),
    );
  }
  return result;
}

// ── Exported component ───────────────────────────────────

export function PPCWarningsTable({
  warnings,
  testStats,
  fallbackStats,
  overlays,
  indicators,
  indicatorIds,
  notes,
  onSelect,
  showOverlay = true,
}: {
  readonly warnings: readonly PPCWarning[];
  readonly testStats: readonly PPCTestStat[];
  /** Summary strips for variables whose PPC test stats were not evaluated. */
  readonly fallbackStats?: readonly SummaryStatData[];
  readonly overlays: readonly PPCOverlay[];
  readonly indicators: readonly Pick<ObservationSpec<string | null>, "id" | "name">[];
  /** Include variables even when predictive checks were not evaluated so findings stay visible. */
  readonly indicatorIds?: readonly IndicatorId[];
  readonly notes?: ReadonlyMap<IndicatorId, readonly string[]>;
  readonly onSelect?: (id: IndicatorId) => void;
  /** Omit the inline overlay column when history charts already sit on the graph or above. */
  readonly showOverlay?: boolean;
}) {
  const rows = useMemo(
    () =>
      buildRows({
        warnings,
        testStats,
        fallbackStats,
        overlays,
        indicators,
        indicatorIds,
        notesById: notes,
      }),
    [warnings, testStats, fallbackStats, overlays, indicators, indicatorIds, notes],
  );
  const showNotes = rows.some((row) => row.notes.length > 0);
  const columns = useMemo(
    () => buildColumns(showOverlay, showNotes, onSelect),
    [showOverlay, showNotes, onSelect],
  );
  if (rows.length === 0) return null;

  return (
    <InfoTable
      columns={columns}
      data={rows}
      compact
      estimateRowHeight={54}
      sorting={false}
      filtering={rows.length > 6}
    />
  );
}
