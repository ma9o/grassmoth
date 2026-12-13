import { ChartFigure } from "@/components/charts/chart-figure";
import { CHART_COLORS } from "@/components/charts/chart-tokens";
import { DrawsChart } from "@/components/charts/draws-chart";
import { extentOf } from "@/components/charts/plot-geometry";
import { ResponseChart, SpecLawChart } from "@/components/charts/spec-chart";
import { coefficientUses } from "@/lib/model-accessors";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import {
  glyphKey,
  plotsForSelection,
  type ResponseAxis,
  type SpecGlyph,
  type SpecPlots,
} from "@/lib/model-asset/spec-plots";
import type { StateTrajectory } from "@/lib/model-asset/spec-trajectories";
import { levelCodebook } from "@/lib/model-asset/value-scale";
import { Hint, Section } from "../scope-primitives";
import { ParameterLawSections } from "./law-sections";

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
        note={trajectory.note}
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

function distributionShapeHint(glyph: Extract<SpecGlyph, { kind: "distribution" }>): string | null {
  if (glyph.law.shape.kind !== "plot") return null;
  const { curve, binWidth, atoms } = glyph.law.shape.value;
  const isIndicator = glyph.selection.kind === "indicator";
  if (curve.length === 0 && atoms !== null) {
    if (atoms[0] !== atoms[1]) {
      return isIndicator
        ? "Point mass in reading units; the dashed box spans its range across aligned parameter draws."
        : "Point mass on its value axis; the dashed box spans its range across aligned parameter draws.";
    }
    return isIndicator ? "Point mass in reading units." : "Point mass on its value axis.";
  }
  if (binWidth !== undefined) {
    return "The horizontal axis is in reading units. Bars share a probability scale.";
  }
  return isIndicator
    ? "The horizontal axis is in reading units. Each density curve is scaled to its own peak height so widths can be compared."
    : "Conditional law on its value axis. Each bell is scaled to its own peak.";
}

function hasDistributionEnvelope(glyph: Extract<SpecGlyph, { kind: "distribution" }>): boolean {
  if (glyph.uses.length > 0) return true;
  if (!glyph.retained || glyph.law.shape.kind !== "plot") return false;
  const { curve, atoms } = glyph.law.shape.value;
  return curve.some((point) => point.max > point.min) || (atoms !== null && atoms[0] !== atoms[1]);
}

function axisHint(axis: ResponseAxis): string {
  if (axis.law) return `${axis.label} · initial law`;
  if (axis.given.length > 0) return `${axis.label} · first-day input on the schedule range`;
  return `${axis.label} · saved trajectory range`;
}

function DistributionGlyphSection({
  glyph,
}: {
  readonly glyph: Extract<SpecGlyph, { kind: "distribution" }>;
}) {
  const shapeHint = distributionShapeHint(glyph);
  const codebook = levelCodebook(glyph.law.scale);
  return (
    <Section title={glyph.label} wide>
      <SpecLawChart
        law={glyph.law}
        width={330}
        height={112}
        detail
        showLabel={glyph.law.label !== glyph.label}
        retained={glyph.retained}
      />
      {codebook && <Hint>{codebook}</Hint>}
      {shapeHint && <Hint>{shapeHint}</Hint>}
      {hasDistributionEnvelope(glyph) && (
        <Hint>
          {glyph.retained
            ? "The fill is the pointwise median across aligned posterior draws. The outline spans all conditional laws."
            : "The fill uses the authored prior medians. The outline spans the conditional laws across aligned parameter draws."}
        </Hint>
      )}
    </Section>
  );
}

function ResponseGlyphSection({
  glyph,
}: {
  readonly glyph: Extract<SpecGlyph, { kind: "response" }>;
}) {
  const several = glyph.slices.length > 1;
  const reading = glyph.selection.kind === "indicator";
  const singlePoint = glyph.slices.every(
    (slice) => slice.plot.kind === "plot" && slice.plot.value.points.length === 1,
  );
  const codebook = levelCodebook(glyph.outputScale);
  return (
    <Section title={reading ? "Expected reading" : glyph.label} wide>
      {glyph.slices.map((slice) => {
        const axis = slice.plot.kind === "plot" ? slice.plot.value.axis : null;
        return (
          <div key={slice.input ?? "constant"} className="space-y-1">
            <p>
              {glyph.units}
              {axis && ` vs. ${axis.label}`}
            </p>
            <ResponseChart
              slice={slice}
              width={330}
              height={132}
              outputScale={glyph.outputScale}
              output={glyph.output}
              detail
              reading={reading}
              retained={glyph.retained}
            />
            {axis && <Hint>{axisHint(axis)}</Hint>}
          </div>
        );
      })}
      {codebook && <Hint>{codebook}</Hint>}
      {reading && (
        <Hint>
          {singlePoint
            ? "The point shows the expected reading at the fixed initial state."
            : "The line shows the expected reading as the state changes."}
        </Hint>
      )}
      {(glyph.uses.length > 0 || several) && (
        <Hint>
          {glyph.retained ? (
            "The solid line is the pointwise median across aligned posterior draws. Outlines trace the outside of all curves."
          ) : (
            <>
              The solid line uses the authored prior medians. Outlines trace the outside of the
              aligned curves.
              {several &&
                " The reference holds other states at their initial centres. Each outlined curve holds them at its own first-day values."}
            </>
          )}
        </Hint>
      )}
      {glyph.output?.kind === "samples" && (
        <Hint>Dots at right show the first-day outputs. {glyph.output.note}</Hint>
      )}
      {glyph.output?.kind === "unavailable" && <Hint>{glyph.output.reason}</Hint>}
    </Section>
  );
}

function GlyphSection({ glyph }: { readonly glyph: SpecGlyph }) {
  if (glyph.kind === "distribution") return <DistributionGlyphSection glyph={glyph} />;
  return <ResponseGlyphSection glyph={glyph} />;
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
  const construct =
    selection.kind === "construct" && !selection.glyph
      ? context.entities.constructById.get(selection.id)
      : undefined;
  const trajectory = construct ? plots.trajectories.get(construct.id) : undefined;
  const uses = construct
    ? coefficientUses(construct.coefficients)
    : glyphs.flatMap((glyph) => glyph.uses);
  return (
    <>
      {trajectory && <TrajectorySection trajectory={trajectory} />}
      {glyphs.map((glyph) => (
        <GlyphSection
          key={glyph.kind === "distribution" ? glyph.label : glyphKey(glyph.selection)}
          glyph={glyph}
        />
      ))}
      {uses.length > 0 && <ParameterLawSections context={context} uses={uses} />}
    </>
  );
}
