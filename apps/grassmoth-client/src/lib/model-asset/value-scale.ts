import type { Measurement } from "@grassmoth/api-types";
import { formatSignificant } from "@/lib/utils/format";

/** How a plotted coordinate's numeric values map to display labels. */
export type ValueScale =
  | { readonly kind: "numeric" }
  | { readonly kind: "levels"; readonly labels: readonly string[] };

export const NUMERIC_SCALE: ValueScale = { kind: "numeric" };

/** Exhaustive projection from the backend's measurement union to its display scale. */
export function measurementScale(measurement: Measurement): ValueScale {
  switch (measurement.dtype) {
    case "continuous":
    case "binary":
    case "count": {
      return NUMERIC_SCALE;
    }
    case "ordinal":
    case "categorical": {
      return { kind: "levels", labels: measurement.levels };
    }
  }
}

/** Format one value on its scale: exact integer level names, else significant digits. */
export function formatScaleValue(value: number, scale: ValueScale): string {
  if (scale.kind === "levels" && Number.isInteger(value)) {
    const label = scale.labels[value];
    if (label !== undefined) return label;
  }
  return formatSignificant(value);
}

/** Ordered codebook legend when a scale maps integer codes to named levels. */
export function levelCodebook(scale: ValueScale): string | null {
  if (scale.kind !== "levels") return null;
  return scale.labels.map((label, index) => `${index}: ${label}`).join(" · ");
}
