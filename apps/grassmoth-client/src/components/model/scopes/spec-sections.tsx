import type { ConstructSpec, IndicatorSpec } from "@grassmoth/api-types";
import { ChartFigure } from "@/components/charts/chart-figure";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { DrawsChart } from "@/components/charts/draws-chart";
import { extentOf } from "@/components/charts/plot-geometry";
import { ResponseChart, SpecLawChart } from "@/components/charts/spec-chart";
import { coefficientUses } from "@/lib/model-accessors";
import { ownLawUses } from "@/lib/model-asset/laws";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import {
  glyphKey,
  plotsForSelection,
  type SpecGlyph,
  type SpecPlots,
} from "@/lib/model-asset/spec-plots";
import type { StateTrajectory } from "@/lib/model-asset/spec-trajectories";
import { formatScaleValue, levelCodebook } from "@/lib/model-asset/value-scale";
import { Hint, KeyValue, Section } from "../scope-primitives";
import { ParameterLawSections } from "./law-sections";

type DistributionGlyph = Extract<SpecGlyph, { kind: "distribution" }>;
type ResponseGlyph = Extract<SpecGlyph, { kind: "response" }>;

function EnvelopeLegend({ retained }: { readonly retained: boolean }) {
  const ink = cssColor(retained ? CHART_COLORS.posterior : CHART_COLORS.prior);
  return (
    <div className="flex items-center gap-3 text-[10px] text-muted-foreground">
      <span className="inline-flex items-center gap-1.5">
        <svg width={14} height={6} aria-hidden="true">
          <line x1={0} x2={14} y1={3} y2={3} stroke={ink} strokeWidth={1.75} />
        </svg>
        {retained ? "posterior median" : "prior median"}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <svg width={14} height={6} aria-hidden="true">
          <line
            x1={0}
            x2={14}
            y1={3}
            y2={3}
            stroke={ink}
            strokeWidth={1.25}
            strokeDasharray="3 1.5"
          />
        </svg>
        draws
      </span>
    </div>
  );
}

function TrajectorySection({ trajectory }: { readonly trajectory: StateTrajectory }) {
  const title =
    trajectory.kind === "paths" && trajectory.retained ? "Posterior trajectory" : "Trajectory law";
  if (trajectory.kind === "unavailable") {
    return (
      <Section title={title} wide>
        <Hint>{trajectory.reason}</Hint>
      </Section>
    );
  }
  const origin = trajectory.timeOrigin === "relative" ? null : trajectory.timeOrigin;
  const span = extentOf(trajectory.times);
  return (
    <Section title={title} wide>
      <ChartFigure
        title={trajectory.retained ? "Saved posterior draws" : "Authored schedule"}
        height={150}
        {...(span ? { timeline: { domain: span, origin } } : {})}
      >
        {(view) => (
          <DrawsChart
            label={trajectory.label}
            times={trajectory.times}
            timeOrigin={origin}
            height={view.height}
            timeWindow={view.timeWindow}
            layers={[
              {
                key: "trajectory",
                label: trajectory.label,
                color: trajectory.retained ? CHART_COLORS.posterior : CHART_COLORS.prior,
                points: trajectory.times.length <= 1,
                rows: trajectory.rows.map((values, index) => ({
                  key: String(index),
                  label: `Draw ${index + 1}`,
                  values,
                })),
              },
            ]}
          />
        )}
      </ChartFigure>
    </Section>
  );
}

function hasDistributionEnvelope(glyph: DistributionGlyph): boolean {
  if (glyph.uses.length > 0) return true;
  if (!glyph.retained || glyph.law.shape.kind !== "plot") return false;
  const { curve, atoms } = glyph.law.shape.value;
  return curve.some((point) => point.max > point.min) || (atoms !== null && atoms[0] !== atoms[1]);
}

function fixedPointValue(glyph: DistributionGlyph): number | null {
  if (glyph.law.shape.kind !== "plot") return null;
  const { curve, atoms } = glyph.law.shape.value;
  return curve.length === 0 && atoms !== null && atoms[0] === atoms[1] ? atoms[0] : null;
}

function fixedStateRows(glyphs: readonly DistributionGlyph[]) {
  const rows: (readonly [string, string])[] = [];
  for (const glyph of glyphs) {
    const value = fixedPointValue(glyph);
    if (value === null) return null;
    const label = glyph.label === "Initial law" ? "Initial" : glyph.label;
    rows.push([label, `${formatScaleValue(value, glyph.law.scale)} (deterministic)`]);
  }
  return rows;
}

function StateLawsSection({ glyphs }: { readonly glyphs: readonly DistributionGlyph[] }) {
  if (glyphs.length === 0) return null;
  const fixedRows = fixedStateRows(glyphs);
  if (fixedRows) {
    return (
      <Section title="State laws">
        <KeyValue rows={fixedRows} />
      </Section>
    );
  }
  const hasEnvelope = glyphs.some((glyph) => hasDistributionEnvelope(glyph));
  const retainedEnvelope = glyphs.some((glyph) => hasDistributionEnvelope(glyph) && glyph.retained);
  const paired = glyphs.length > 1;
  return (
    <Section title="State laws" wide>
      <div className={paired ? "grid grid-cols-2 gap-2.5" : undefined}>
        {glyphs.map((glyph) => (
          <SpecLawChart
            key={glyph.label}
            law={glyph.law}
            width={paired ? 148 : 306}
            height={paired ? 96 : 112}
            detail
            showLabel
            retained={glyph.retained}
          />
        ))}
      </div>
      {hasEnvelope && <EnvelopeLegend retained={retainedEnvelope} />}
    </Section>
  );
}

function DistributionGlyphSection({ glyph }: { readonly glyph: DistributionGlyph }) {
  const codebook = levelCodebook(glyph.law.scale);
  const title = glyph.selection.kind === "indicator" ? "Conditional law" : glyph.label;
  return (
    <Section title={title} wide>
      <SpecLawChart
        law={glyph.law}
        width={306}
        height={112}
        detail
        showLabel={glyph.law.label !== title}
        retained={glyph.retained}
      />
      {codebook && <Hint>{codebook}</Hint>}
      {hasDistributionEnvelope(glyph) && <EnvelopeLegend retained={glyph.retained} />}
    </Section>
  );
}

function constantResponseValue(glyph: ResponseGlyph): string | null {
  if (glyph.uses.length > 0 || glyph.slices.length !== 1) return null;
  const slice = glyph.slices[0];
  if (slice?.input !== null || slice.plot.kind !== "plot" || slice.plot.value.points.length !== 1) {
    return null;
  }
  const point = slice.plot.value.points[0];
  return point === undefined ? null : formatScaleValue(point.value, glyph.outputScale);
}

function outputTimeBadge(note: string): string | null {
  const match = /^At ([^.]+)\./u.exec(note);
  return match?.[1] ?? null;
}

function ResponseGlyphSection({ glyph }: { readonly glyph: ResponseGlyph }) {
  const constantValue = constantResponseValue(glyph);
  if (constantValue !== null) {
    return (
      <Section title="Output">
        <KeyValue rows={[["Constant", `${constantValue} · ${glyph.units}`]]} />
      </Section>
    );
  }
  const several = glyph.slices.length > 1;
  const reading = glyph.selection.kind === "indicator";
  const codebook = levelCodebook(glyph.outputScale);
  const outputDate = glyph.output?.kind === "samples" ? outputTimeBadge(glyph.output.note) : null;
  return (
    <Section title={reading ? "Expected reading" : glyph.label} wide>
      {glyph.slices.map((slice) => {
        const axis = slice.plot.kind === "plot" ? slice.plot.value.axis : null;
        return (
          <div key={slice.input ?? "constant"} className="space-y-1">
            <p className="m-0 text-[11px] text-muted-foreground">
              {glyph.units}
              {axis && ` vs. ${axis.label}`}
            </p>
            <ResponseChart
              slice={slice}
              width={306}
              height={132}
              outputScale={glyph.outputScale}
              output={glyph.output}
              detail
              reading={reading}
              retained={glyph.retained}
            />
          </div>
        );
      })}
      {outputDate && (
        <Hint>
          {outputDate} · {glyph.units}
        </Hint>
      )}
      {codebook && <Hint>{codebook}</Hint>}
      {(glyph.uses.length > 0 || several) && <EnvelopeLegend retained={glyph.retained} />}
      {glyph.output?.kind === "unavailable" && <Hint>{glyph.output.reason}</Hint>}
    </Section>
  );
}

function GlyphSection({ glyph }: { readonly glyph: SpecGlyph }) {
  if (glyph.kind === "distribution") return <DistributionGlyphSection glyph={glyph} />;
  return <ResponseGlyphSection glyph={glyph} />;
}

function specParameterUses(
  construct: ConstructSpec | undefined,
  indicator: IndicatorSpec | undefined,
  glyphs: readonly SpecGlyph[],
) {
  if (construct) return coefficientUses(construct.coefficients);
  if (indicator) return ownLawUses(indicator);
  return glyphs.flatMap((glyph) => glyph.uses);
}

export function SpecSections({
  context,
  selection,
  plots,
}: {
  readonly context: ScopeContext;
  readonly selection: EntitySelection;
  readonly plots: SpecPlots;
}) {
  const glyphs = plotsForSelection(plots, selection);
  const hasGlyph = selection.kind !== "indicator" && selection.glyph !== undefined;
  const construct =
    selection.kind === "construct" && !hasGlyph
      ? context.entities.constructById.get(selection.id)
      : undefined;
  const indicator =
    selection.kind === "indicator" ? context.entities.indicatorById.get(selection.id) : undefined;
  const trajectory = construct ? plots.trajectories.get(construct.id) : undefined;
  const uses = specParameterUses(construct, indicator, glyphs);
  const stateGlyphs = construct ? glyphs.filter((glyph) => glyph.kind === "distribution") : [];
  const restGlyphs = construct ? glyphs.filter((glyph) => glyph.kind !== "distribution") : glyphs;
  return (
    <>
      {trajectory && <TrajectorySection trajectory={trajectory} />}
      {stateGlyphs.length > 0 && <StateLawsSection glyphs={stateGlyphs} />}
      {restGlyphs.map((glyph) => (
        <GlyphSection
          key={`${glyph.kind}:${glyph.label}:${glyphKey(glyph.selection)}`}
          glyph={glyph}
        />
      ))}
      {uses.length > 0 && <ParameterLawSections context={context} uses={uses} />}
    </>
  );
}
