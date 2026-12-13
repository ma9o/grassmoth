"use client";

import type { ReactNode } from "react";
import { DAG_COLORS } from "@/lib/dag/palette";

interface DagNodeShellProps {
  readonly width: number;
  readonly height: number;
  readonly title?: string;
  readonly subtitle?: string;
  /** Card fill. Defaults to the theme card color. */
  readonly fill?: string;
  /** Border accent (e.g. sign color, status). Defaults to the theme border. */
  readonly accent?: string;
  readonly dashed?: boolean;
  readonly highlighted?: boolean;
  /** Outcome nodes get a heavier border. */
  readonly outcome?: boolean;
  /** Height of the tinted top title band; omit for a uniform card fill. */
  readonly headerHeight?: number;
  readonly children?: ReactNode;
}

function shellStrokeWidth(highlighted: boolean | undefined, outcome: boolean | undefined): number {
  if (highlighted) return 2.4;
  if (outcome) return 1.9;
  return 1.3;
}

function shellStroke(accent: string | undefined, outcome: boolean | undefined): string {
  if (accent !== undefined) return accent;
  if (outcome) return DAG_COLORS.slate;
  return DAG_COLORS.line2;
}

/**
 * The shared SVG card shell both DAG kinds build on: a rounded rect with an
 * optional title/subtitle and header band. Variants render their body (badges, trajectory
 * charts, glyphs, do() controls) as children.
 */
export function DagNodeShell({
  width,
  height,
  title,
  subtitle,
  fill,
  accent,
  dashed,
  highlighted,
  outcome,
  headerHeight,
  children,
}: DagNodeShellProps) {
  const strokeWidth = shellStrokeWidth(highlighted, outcome);
  const stroke = shellStroke(accent, outcome);
  const r = 10;
  return (
    <>
      <rect
        width={width}
        height={height}
        rx={r}
        fill={fill ?? "var(--card)"}
        filter="url(#dag-card-shadow)"
      />
      {headerHeight !== undefined && (
        <>
          <path
            d={`M0,${r} Q0,0 ${r},0 L${width - r},0 Q${width},0 ${width},${r} L${width},${headerHeight} L0,${headerHeight} Z`}
            fill={outcome ? "#edf2f7" : DAG_COLORS.col}
          />
          <line
            x1={0.5}
            x2={width - 0.5}
            y1={headerHeight}
            y2={headerHeight}
            stroke={DAG_COLORS.line}
            strokeWidth={0.9}
          />
        </>
      )}
      <rect
        width={width}
        height={height}
        rx={r}
        fill="none"
        stroke={stroke}
        strokeWidth={strokeWidth}
        strokeDasharray={dashed ? "6,4" : undefined}
        style={{ transition: "stroke 180ms" }}
      />
      {title ? (
        <text x={14} y={24} fontSize={13} fontWeight={650} fill="var(--foreground)">
          {title}
        </text>
      ) : null}
      {subtitle ? (
        <text x={14} y={40} fontSize={9.5} fill="var(--muted-foreground)">
          {subtitle}
        </text>
      ) : null}
      {children}
    </>
  );
}
