import type {
  DensityCurve,
  DistributionId,
  DynamicalModelSpec,
  ModelDiffOutput,
  NumPyroDistribution,
} from "@grassmoth/api-types";
import { presentEntries } from "@/lib/model-accessors";
import { distributionArgumentText, distributionText } from "@/lib/utils/distribution-format";
import { recordValue } from "./action-presentation";
import { authoredPriorPlot } from "./authored-prior-plot";
import { PlotUnavailable } from "./expression-evaluation";
import { humanize } from "./selection";

export type ChangeKind = "Added" | "Updated" | "Removed";

const SCALAR_KEYS = new Set(["role", "temporal_status", "step"]);

export function changeKind(removed: boolean, existed: boolean): ChangeKind {
  if (removed) return "Removed";
  if (existed) return "Updated";
  return "Added";
}

/** Plot a scalar prior density when supported; returns null for Delta, joint, or vector laws. */
export function scalarPriorCurve(
  dist: NumPyroDistribution | undefined,
  spec: DynamicalModelSpec | null,
  id: DistributionId | null,
): DensityCurve | null {
  if (!dist || dist.distribution === "Delta" || (id !== null && spec?.law_layouts[id])) {
    return null;
  }
  try {
    return authoredPriorPlot(dist);
  } catch (error) {
    if (error instanceof PlotUnavailable) return null;
    throw error;
  }
}

export function formatDistSummary(
  dist: NumPyroDistribution | undefined,
  spec: DynamicalModelSpec | null,
  id: DistributionId,
): string | null {
  if (!dist) return null;
  if (dist.distribution === "MixtureSameFamily") {
    const layout = spec?.law_layouts[id];
    const coords = layout
      ? layout.parameters.reduce((sum, [, elems]) => sum + elems.length, 0) +
        layout.constructs.length
      : null;
    return coords === null ? "Retained joint law" : `Retained joint law (${coords} coordinates)`;
  }
  if (dist.distribution === "Delta" && dist.params.v !== undefined) {
    return `Delta(${distributionArgumentText(dist.params.v)})`;
  }
  return distributionText(dist);
}

const COLLECTION_NOUNS: Readonly<Record<string, readonly [string, string]>> = {
  indicators: ["indicator", "indicators"],
  dynamics: ["dynamics term", "dynamics terms"],
  mechanisms: ["mechanism", "mechanisms"],
};

function summarizeCollection(item: unknown, noun: readonly [string, string]): string | null {
  const record = recordValue(item);
  const count = record ? Object.keys(record).length : 0;
  return count > 0 ? `${count} ${count === 1 ? noun[0] : noun[1]}` : null;
}

function summarizeEntry(key: string, item: unknown): string | null {
  if (key === "reasoning") {
    const reasoning = recordValue(item);
    const text = typeof reasoning?.text === "string" ? reasoning.text.trim() : "";
    if (text.length === 0) return null;
    return text.length > 140 ? `${text.slice(0, 139)}…` : text;
  }
  if (SCALAR_KEYS.has(key) && (typeof item === "string" || typeof item === "number")) {
    return `${humanize(key)}: ${humanize(String(item))}`;
  }
  const noun = COLLECTION_NOUNS[key];
  return noun ? summarizeCollection(item, noun) : null;
}

export function summarizePatch(value: unknown): string | null {
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  const record = recordValue(value);
  if (!record) return null;
  const entries = Object.entries(record).filter(([, item]) => item !== undefined);
  if (entries.length === 0) return null;
  const parts = entries.flatMap(([key, item]) => {
    const part = summarizeEntry(key, item);
    return part === null ? [] : [part];
  });
  if (parts.length > 0) return parts.join(" · ");
  return `Changed: ${entries.map(([key]) => humanize(key)).join(", ")}`;
}

export function coveredDistributionIds(
  changes: ModelDiffOutput["changes"],
  before: DynamicalModelSpec | null,
  after: DynamicalModelSpec | null,
): ReadonlySet<DistributionId> {
  const ids = [
    ...presentEntries(changes.constructs ?? {}).flatMap(([id]) => [
      before?.constructs[id]?.distribution ?? null,
      after?.constructs[id]?.distribution ?? null,
    ]),
    ...presentEntries(changes.parameters ?? {}).flatMap(([id]) => [
      before?.parameters[id]?.distribution ?? null,
      after?.parameters[id]?.distribution ?? null,
    ]),
  ].filter((id): id is DistributionId => id !== null);
  return new Set(ids);
}

export function formatDistTransition(
  kind: ChangeKind,
  beforeText: string | null,
  afterText: string | null,
): string | null {
  if (kind === "Updated" && beforeText && afterText && beforeText !== afterText) {
    return `${beforeText} → ${afterText}`;
  }
  if (kind === "Added") return afterText;
  return afterText ?? beforeText;
}
