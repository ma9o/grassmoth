"use client";

import type { IndicatorEmpiricalProfile } from "@grassmoth/api-types";
import { formatScaleValue, type ValueScale } from "@/lib/model-asset/value-scale";
import { CHART_COLORS, cssColor } from "./chart-tokens";
import { type Domain, extentOf, jitter } from "./plot-geometry";

export function profileDomain(
  profile: IndicatorEmpiricalProfile,
  values: readonly (number | null)[],
): Domain | null {
  return extentOf([profile.min, profile.max, ...values]);
}

/**
 * An indicator's prepared observations on one axis: every observation as a dot over the
 * interquartile box, the median as a bar and the mean as a hollow diamond.
 */
export function ProfileMarks({
  profile,
  values,
  x,
  top,
  height,
}: {
  readonly profile: IndicatorEmpiricalProfile;
  readonly values: readonly (number | null)[];
  readonly x: (value: number) => number;
  readonly top: number;
  readonly height: number;
}) {
  const mid = top + height / 2;
  const box = Math.min(16, height - 2);
  const ink = cssColor(CHART_COLORS.observed);
  const whisker = cssColor(CHART_COLORS.axis);
  const band = cssColor(CHART_COLORS.reference);
  const { min, q25, q50, q75, max, mean } = profile;
  return (
    <g>
      {min != null && max != null && (
        <line
          x1={x(min)}
          x2={x(max)}
          y1={mid}
          y2={mid}
          stroke={whisker}
          strokeOpacity={0.7}
          strokeWidth={1.25}
        />
      )}
      {q25 != null && q75 != null && (
        <rect
          x={x(q25)}
          y={mid - box / 2}
          width={Math.max(2, x(q75) - x(q25))}
          height={box}
          rx={2}
          fill={band}
          fillOpacity={0.22}
          stroke={band}
          strokeOpacity={0.65}
          strokeWidth={1}
        />
      )}
      {values.map((value, index) =>
        value == null ? null : (
          <circle
            // eslint-disable-next-line react/no-array-index-key -- observations are positional
            key={index}
            cx={x(value)}
            cy={mid - box / 2 + jitter(index) * box}
            r={height > 20 ? 1.9 : 1.2}
            fill={ink}
            fillOpacity={0.55}
          />
        ),
      )}
      {q50 != null && (
        <line
          x1={x(q50)}
          x2={x(q50)}
          y1={mid - box / 2 - 1}
          y2={mid + box / 2 + 1}
          stroke={ink}
          strokeWidth={2.2}
        />
      )}
      {mean != null && (
        <path
          d={`M${x(mean)},${mid - 4}L${x(mean) + 4},${mid}L${x(mean)},${mid + 4}L${x(mean) - 4},${mid}Z`}
          fill="var(--card)"
          stroke={ink}
          strokeWidth={1.2}
        />
      )}
    </g>
  );
}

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
