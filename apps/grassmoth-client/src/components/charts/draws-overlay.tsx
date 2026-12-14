"use client";

import { formatSignificant } from "@/lib/utils/format";
import { ValueGridlines } from "./chart-frame";
import { CHART_COLORS, cssColor } from "./chart-tokens";
import type { DrawLayer, DrawRow, DrawsGeometry, ObservedPoints } from "./draws-chart";
import { type Domain, type Margin, timeTicks, valueTicks } from "./plot-geometry";

export interface HoverState {
  readonly index: number;
  readonly layer: DrawLayer | null;
  readonly row: DrawRow | null;
}

export function hoverReadout({
  hoveredTime,
  hover,
  observed,
  outside,
  total,
  dateLabel,
  valueLabel,
}: {
  readonly hoveredTime: number | undefined;
  readonly hover: HoverState | null;
  readonly observed: ObservedPoints | undefined;
  readonly outside: number;
  readonly total: number;
  readonly dateLabel: (time: number) => string;
  readonly valueLabel: (value: number) => string;
}): string | null {
  if (hoveredTime === undefined) {
    return outside > 0 ? `${outside} of ${total} draws leave the frame` : null;
  }
  const hoveredValue = hover?.row?.values[hover.index];
  const observedValue = hover ? observed?.values[hover.index] : undefined;
  return [
    dateLabel(hoveredTime),
    hover?.row && hover.layer && hoveredValue != null
      ? `${hover.layer.label} · ${hover.row.label}: ${valueLabel(hoveredValue)}`
      : null,
    observedValue != null && observed ? `${observed.label}: ${valueLabel(observedValue)}` : null,
  ]
    .filter((part) => part !== null)
    .join(" · ");
}

const COMPACT_FONT = 8.5;
const COMPACT_MIN_WIDTH = 120;
const COMPACT_MIN_HEIGHT = 36;
const FULL_MARGIN: Margin = { left: 46, right: 12, top: 16, bottom: 22 };
const COMPACT_MARGIN: Margin = { left: 1, right: 1, top: 2, bottom: 2 };

export interface CompactBounds {
  readonly low: string;
  readonly high: string;
  readonly leftMargin: number;
}

export function drawsMargin(compact: boolean, bounds: CompactBounds | null): Margin {
  if (!compact) return FULL_MARGIN;
  return bounds ? { ...COMPACT_MARGIN, left: bounds.leftMargin, right: 2 } : COMPACT_MARGIN;
}

function truncateCompactLabel(value: string, max = 7): string {
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

/** Compute compact y-bound labels and left gutter width for graph-card charts (omitted on tiny chips). */
export function compactBoundsFor(
  size: { readonly width: number; readonly height: number },
  limits: Domain | null,
  levels: readonly string[] | null,
): CompactBounds | null {
  if (size.width < COMPACT_MIN_WIDTH || size.height < COMPACT_MIN_HEIGHT) return null;
  if (levels && levels.length > 0) {
    const low = truncateCompactLabel(levels[0] ?? "");
    const high = truncateCompactLabel(levels.at(-1) ?? low);
    const chars = Math.max(low.length, high.length);
    return { low, high, leftMargin: Math.min(44, Math.ceil(chars * COMPACT_FONT * 0.62 + 5)) };
  }
  if (!limits) return null;
  const low = truncateCompactLabel(formatSignificant(limits[0]));
  const high = truncateCompactLabel(formatSignificant(limits[1]));
  const chars = Math.max(low.length, high.length);
  return { low, high, leftMargin: Math.min(44, Math.ceil(chars * COMPACT_FONT * 0.62 + 5)) };
}

/** Compact y-min/y-max bounds and clipped-draw pill for graph trajectory cards. */
export function CompactAnnotations({
  geometry,
  bounds,
  outside,
}: {
  readonly geometry: DrawsGeometry;
  readonly bounds: CompactBounds | null;
  readonly outside: number;
}) {
  if (!bounds) return null;
  const { box } = geometry;
  const clipText = outside > 0 ? `${outside} clipped` : null;
  const pillWidth = clipText ? clipText.length * 4.7 + 8 : 0;
  return (
    <g pointerEvents="none" fill={cssColor(CHART_COLORS.axis)}>
      <g fontSize={COMPACT_FONT} textAnchor="end">
        {bounds.low === bounds.high ? (
          <text x={box.left - 3} y={box.top + box.height / 2 + 3}>
            {bounds.low}
          </text>
        ) : (
          <>
            <text x={box.left - 3} y={box.top + 7.5}>
              {bounds.high}
            </text>
            <text x={box.left - 3} y={box.top + box.height - 1}>
              {bounds.low}
            </text>
          </>
        )}
      </g>
      {clipText && (
        <g>
          <rect
            x={box.left + box.width - pillWidth - 1}
            y={box.top}
            width={pillWidth}
            height={11.5}
            rx={3}
            fill="var(--card)"
            fillOpacity={0.88}
          />
          <text x={box.left + box.width - 5} y={box.top + 8.5} textAnchor="end" fontSize={8}>
            {clipText}
          </text>
        </g>
      )}
    </g>
  );
}

export function ChartAxes({
  geometry,
  timeOrigin,
  levels,
  xLabel,
}: {
  readonly geometry: DrawsGeometry;
  readonly timeOrigin: string | null;
  readonly levels: readonly string[] | null;
  readonly xLabel: string | null;
}) {
  const { box, timeDomain, valueDomain, x, y } = geometry;
  const rows = levels
    ? levels.flatMap((level, index) =>
        index % Math.ceil(levels.length / 6) === 0 ? [{ value: index, label: level }] : [],
      )
    : valueTicks(valueDomain, Math.max(2, Math.round(box.height / 40)));
  const columns = timeTicks(timeDomain, timeOrigin, Math.max(2, Math.round(box.width / 90)));
  const bottom = box.top + box.height;
  return (
    <g fontSize={10} fill={cssColor(CHART_COLORS.axis)}>
      <ValueGridlines box={box} y={y} ticks={rows} />
      {columns.map((tick) => (
        <g key={tick.value}>
          <line
            x1={x(tick.value)}
            x2={x(tick.value)}
            y1={box.top}
            y2={bottom}
            stroke={cssColor(CHART_COLORS.grid)}
            strokeOpacity={0.6}
          />
          <text x={x(tick.value)} y={bottom + 14} textAnchor="middle">
            {tick.label}
          </text>
        </g>
      ))}
      {xLabel && (
        <text x={box.left + box.width} y={bottom + 14} textAnchor="end" fontSize={9}>
          {xLabel}
        </text>
      )}
    </g>
  );
}

export function ObservedMarks({
  observed,
  times,
  geometry,
  compact,
  describe,
}: {
  readonly observed: ObservedPoints;
  readonly times: readonly number[];
  readonly geometry: DrawsGeometry;
  readonly compact: boolean;
  readonly describe: (index: number, value: number) => string;
}) {
  const { x, y } = geometry;
  const color = cssColor(CHART_COLORS.observed);
  return (
    <g>
      {observed.values.map((value, index) => {
        const time = times[index];
        if (value == null || time === undefined || !Number.isFinite(value)) return null;
        const start = observed.supportStart?.[index];
        const end = observed.supportEnd?.[index];
        return (
          // eslint-disable-next-line react/no-array-index-key -- observations are positional on the schedule
          <g key={index}>
            {start != null && end != null && end > start && (
              <line
                x1={x(start)}
                x2={x(end)}
                y1={y(value)}
                y2={y(value)}
                stroke={color}
                strokeOpacity={0.35}
                strokeWidth={2}
              />
            )}
            <circle
              cx={x(time)}
              cy={y(value)}
              r={compact ? 1.6 : 2.6}
              fill={color}
              stroke="var(--card)"
              strokeWidth={compact ? 0.5 : 1}
            >
              {!compact && <title>{describe(index, value)}</title>}
            </circle>
          </g>
        );
      })}
    </g>
  );
}
