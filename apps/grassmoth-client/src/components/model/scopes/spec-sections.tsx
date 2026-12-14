import type { ConstructSpec, IndicatorSpec } from "@grassmoth/api-types";
import { ChartFigure } from "@/components/charts/chart-figure";
import { CHART_COLORS, cssColor } from "@/components/charts/chart-tokens";
import { DrawsChart } from "@/components/charts/draws-chart";
import { extentOf } from "@/components/charts/plot-geometry";
import { ResponseChart, SpecLawChart } from "@/components/charts/spec-chart";
import { coefficientUses } from "@/lib/model-accessors";
import { mechanismEquation, readingLine } from "@/lib/model-asset/equations";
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
import { InlineFormula, StateExtraFormulas } from "../node-equations";
import { Hint, Section } from "../scope-primitives";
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

function deterministicStateSummary(glyphs: readonly SpecGlyph[]): string | null {
  const dists = glyphs.filter((glyph): glyph is DistributionGlyph => glyph.kind === "distribution");
  if (dists.length === 0) return null;
  const values = dists.map((glyph) => ({ glyph, value: fixedPointValue(glyph) }));
  if (values.some((item) => item.value === null)) return null;
  const initial = values.find((item) => item.glyph.label === "Initial law");
  return initial?.value == null
    ? "deterministic"
    : `deterministic · initial ${formatScaleValue(initial.value, initial.glyph.law.scale)}`;
}

/** Summarize a purely deterministic state or constant mechanism for inline display in the header. */
export function inlineSpecSummary(
  plots: SpecPlots | null,
  selection: EntitySelection | null,
): string | null {
  if (!plots || !selection) return null;
  const glyphs = plotsForSelection(plots, selection);
  const hasGlyph = selection.kind !== "indicator" && selection.glyph !== undefined;
  if (selection.kind === "construct" && !hasGlyph) return deterministicStateSummary(glyphs);
  if (!hasGlyph) return null;
  const response = glyphs.find((glyph): glyph is ResponseGlyph => glyph.kind === "response");
  const constant = response ? constantResponseValue(response) : null;
  return response && constant !== null ? `constant ${constant} ${response.units}` : null;
}

function StateLawsSection({
  context,
  construct,
  glyphs,
}: {
  readonly context: ScopeContext;
  readonly construct: ConstructSpec;
  readonly glyphs: readonly DistributionGlyph[];
}) {
  if (glyphs.length === 0) return null;
  // Purely deterministic states (e.g. Delta(0)) show inline in the header instead of a card.
  if (glyphs.every((glyph) => fixedPointValue(glyph) !== null)) {
    const hasExtras =
      construct.innovation_family === "student_t" ||
      construct.coefficients.some((c) => c.value === null || c.construct_ids.length > 0);
    return hasExtras ? (
      <Section title="State laws">
        <StateExtraFormulas state={construct} entities={context.entities} />
      </Section>
    ) : null;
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
      <StateExtraFormulas state={construct} entities={context.entities} />
    </Section>
  );
}

function DistributionGlyphSection({
  context,
  glyph,
}: {
  readonly context: ScopeContext;
  readonly glyph: DistributionGlyph;
}) {
  const codebook = levelCodebook(glyph.law.scale);
  const indicator =
    glyph.selection.kind === "indicator"
      ? context.entities.indicatorById.get(glyph.selection.id)
      : undefined;
  const formula = indicator ? readingLine(context.entities, indicator).law : null;
  const title = glyph.selection.kind === "indicator" ? "Conditional law" : glyph.label;
  return (
    <Section title={title} wide>
      {indicator && (
        <InlineFormula
          operator="~"
          equation={formula}
          standardized={indicator.likelihood?.standardized === true}
        />
      )}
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

function mechanismFormulaFor(context: ScopeContext, glyph: ResponseGlyph) {
  const selection = glyph.selection;
  if (selection.kind === "indicator" || !selection.glyph) return null;
  const edge = selection.kind === "edge" ? context.entities.edgeById.get(selection.id) : undefined;
  const effect =
    selection.kind === "construct"
      ? context.entities.constructById.get(selection.id)
      : edge && context.entities.constructById.get(edge.effect.id);
  if (!effect) return null;
  const mechanism = (edge?.mechanisms ?? effect.dynamics).find(
    (item) => item.id === selection.glyph,
  );
  return mechanism ? mechanismEquation(context.entities, mechanism, effect) : null;
}

function ResponseGlyphSection({
  context,
  glyph,
}: {
  readonly context: ScopeContext;
  readonly glyph: ResponseGlyph;
}) {
  // Constant mechanisms (e.g. carry = 0) render inline in the header instead of a dedicated column.
  if (constantResponseValue(glyph) !== null) return null;
  const several = glyph.slices.length > 1;
  const reading = glyph.selection.kind === "indicator";
  const codebook = levelCodebook(glyph.outputScale);
  const outputDate = glyph.output?.kind === "samples" ? outputTimeBadge(glyph.output.note) : null;
  const formula = reading ? null : mechanismFormulaFor(context, glyph);
  return (
    <Section title={reading ? "Expected reading" : glyph.label} wide>
      {formula && <InlineFormula operator="=" equation={formula} />}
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

function GlyphSection({
  context,
  glyph,
}: {
  readonly context: ScopeContext;
  readonly glyph: SpecGlyph;
}) {
  if (glyph.kind === "distribution") {
    return <DistributionGlyphSection context={context} glyph={glyph} />;
  }
  return <ResponseGlyphSection context={context} glyph={glyph} />;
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
  const stateGlyphs = construct
    ? glyphs.filter((glyph): glyph is DistributionGlyph => glyph.kind === "distribution")
    : [];
  const restGlyphs = construct ? glyphs.filter((glyph) => glyph.kind !== "distribution") : glyphs;
  return (
    <>
      {trajectory && <TrajectorySection trajectory={trajectory} />}
      {construct && stateGlyphs.length > 0 && (
        <StateLawsSection context={context} construct={construct} glyphs={stateGlyphs} />
      )}
      {restGlyphs.map((glyph) => (
        <GlyphSection
          key={`${glyph.kind}:${glyph.label}:${glyphKey(glyph.selection)}`}
          context={context}
          glyph={glyph}
        />
      ))}
      {uses.length > 0 && <ParameterLawSections context={context} uses={uses} />}
    </>
  );
}
