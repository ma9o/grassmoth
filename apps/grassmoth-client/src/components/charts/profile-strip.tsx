import type { IndicatorEmpiricalProfile } from "@grassmoth/api-types";
import { formatScaleValue, type ValueScale } from "@/lib/model-asset/value-scale";

export function profileSummary(profile: IndicatorEmpiricalProfile, scale: ValueScale): string {
  const parts = [`n ${profile.n_obs.toLocaleString()}`];
  if (profile.q50 != null) parts.push(`median ${formatScaleValue(profile.q50, scale)}`);
  if (profile.q25 != null && profile.q75 != null) {
    parts.push(
      `quartiles ${formatScaleValue(profile.q25, scale)}–${formatScaleValue(profile.q75, scale)}`,
    );
  }
  if (profile.mean != null) parts.push(`mean ${formatScaleValue(profile.mean, scale)}`);
  return parts.join(" · ");
}
