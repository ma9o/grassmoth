import type { ConstructSpec, StateAssignment } from "@grassmoth/api-types";
import type { ReactNode } from "react";
import type { ConstructStatus } from "@/lib/dag/construct-statuses";
import { DAG_COLORS } from "@/lib/dag/palette";
import { humanize } from "@/lib/model-asset/selection";
import { DagNodeShell } from "../core/dag-node";
import type { StateGeometry } from "./layered-card-strip";
import {
  assignmentLabel,
  graphButton,
  LayerPill,
  statusAccent,
  truncate,
  WarningMark,
} from "./layered-graph-marks";

function statusLabel(status: ConstructStatus | undefined): string | null {
  if (status === "blocking") return "blocking";
  if (status === "latent") return "latent";
  return null;
}

function cardOpacity(
  dimmed: boolean,
  receded: boolean,
  selected: boolean,
  status: ConstructStatus | undefined,
): number {
  if (dimmed) return 0.24;
  if (receded && !selected) return 0.52;
  if (status === "latent") return 0.68;
  return 1;
}

export function ConstructCard({
  construct,
  width,
  height,
  geometry,
  isOutcome,
  failures,
  status,
  assignments,
  timeOrigin,
  selected,
  dimmed,
  receded = false,
  onSelect,
  children,
}: {
  readonly construct: ConstructSpec;
  readonly width: number;
  readonly height: number;
  readonly geometry: StateGeometry;
  readonly isOutcome: boolean;
  readonly failures: readonly string[];
  readonly status: ConstructStatus | undefined;
  readonly assignments: readonly StateAssignment[];
  readonly timeOrigin: string | null;
  readonly selected: boolean;
  readonly dimmed: boolean;
  readonly receded?: boolean;
  readonly onSelect: () => void;
  readonly children: ReactNode;
}) {
  const label = statusLabel(status);
  const hasAssignments = assignments.length > 0;
  const accent = hasAssignments ? DAG_COLORS.intervention : statusAccent(status);
  const shellAccent = selected ? "var(--primary)" : accent;
  const badge = hasAssignments
    ? `${assignments.length} assignment${assignments.length === 1 ? "" : "s"}`
    : label;
  const badgeColor = accent ?? DAG_COLORS.slate;
  const title = `${isOutcome ? "★ " : ""}${truncate(humanize(construct.name), geometry.title.length)}`;
  const { band, y, size } = geometry.title;

  return (
    <g
      opacity={cardOpacity(dimmed, receded, selected, status)}
      {...graphButton(onSelect)}
      aria-pressed={selected}
      aria-label={humanize(construct.name)}
    >
      <DagNodeShell
        width={width}
        height={height}
        headerHeight={band - 3}
        {...(shellAccent === undefined ? {} : { accent: shellAccent })}
        dashed={status === "latent"}
        highlighted={selected}
        outcome={isOutcome}
      />
      <text x={geometry.strip.x} y={y - 1} fontSize={size} fontWeight={650} fill={DAG_COLORS.ink}>
        {title}
      </text>
      {badge ? (
        <LayerPill
          x={geometry.width - 8}
          y={geometry.pillY}
          label={badge}
          color={badgeColor}
          {...(hasAssignments && timeOrigin !== null
            ? {
                description: assignments
                  .map((event) => assignmentLabel(event, timeOrigin))
                  .join("; "),
              }
            : {})}
        />
      ) : null}
      {children}
      <WarningMark x={geometry.width - 17} y={10} failures={failures} />
    </g>
  );
}
