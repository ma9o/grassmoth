import { ResponseChart, SpecLawChart } from "@/components/charts/spec-chart";
import { coefficientUses } from "@/lib/model-accessors";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import {
  glyphKey,
  plotsForSelection,
  type SpecGlyph,
  type SpecPlots,
} from "@/lib/model-asset/spec-plots";
import { Hint, Section } from "../scope-primitives";
import { ParameterLawSections } from "./law-sections";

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

function GlyphSection({ glyph }: { readonly glyph: SpecGlyph }) {
  if (glyph.kind === "distribution") {
    const shapeHint = distributionShapeHint(glyph);
    return (
      <Section title={glyph.label} wide>
        <SpecLawChart
          law={glyph.law}
          width={368}
          height={112}
          detail
          showLabel={glyph.law.label !== glyph.label}
        />
        {shapeHint && <Hint>{shapeHint}</Hint>}
        {glyph.uses.length > 0 && (
          <Hint>
            The fill uses the authored prior medians. The outline spans the conditional laws across
            aligned parameter draws.
          </Hint>
        )}
      </Section>
    );
  }
  const several = glyph.slices.length > 1;
  const reading = glyph.selection.kind === "indicator";
  const singlePoint = glyph.slices.every(
    (slice) => slice.plot.kind === "plot" && slice.plot.value.points.length === 1,
  );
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
              width={368}
              height={136}
              output={glyph.output}
              detail
              reading={reading}
            />
            {axis && (
              <Hint>
                {axis.label} · {axis.law ? "initial law" : "first-day input on the schedule range"}
              </Hint>
            )}
          </div>
        );
      })}
      {reading && (
        <Hint>
          {singlePoint
            ? "The point shows the expected reading at the fixed initial state."
            : "The line shows the expected reading as the state changes."}
        </Hint>
      )}
      {(glyph.uses.length > 0 || several) && (
        <Hint>
          The solid line uses the authored prior medians. Outlines trace the outside of the aligned
          curves.
          {several &&
            " The reference holds other states at their initial centres. Each outlined curve holds them at its own first-day values."}
        </Hint>
      )}
      {glyph.output?.kind === "draws" && (
        <Hint>Dots at right show the first-day outputs. {glyph.output.note}</Hint>
      )}
      {glyph.output?.kind === "unavailable" && <Hint>{glyph.output.reason}</Hint>}
    </Section>
  );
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
  const uses = construct
    ? coefficientUses(construct.coefficients)
    : glyphs.flatMap((glyph) => glyph.uses);
  return (
    <>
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
