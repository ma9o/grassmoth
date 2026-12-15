import type { EdgeId, MechanismId } from "@grassmoth/api-types";
import type { ScopeContext } from "@/lib/model-asset/scope";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { Hint, Section } from "../scope-primitives";
import { EntitySimulationChecks } from "../simulation-evidence";
import { Reasoning } from "./reasoning";

export type GlyphSelection = Extract<EntitySelection, { readonly kind: "construct" | "edge" }> & {
  readonly glyph: MechanismId;
};

export function EdgeScope({
  context,
  id,
}: {
  readonly context: ScopeContext;
  readonly id: EdgeId;
}) {
  const edge = context.entities.edgeById.get(id);
  if (!edge) return null;
  const step = context.step ?? null;
  if (step === "simulate") {
    return <EntitySimulationChecks context={context} targetId={id} showEmpty />;
  }
  if (step === "prepare_data") {
    return <Hint>No observations recorded on edges.</Hint>;
  }
  return (
    <Section title="Relationship">
      <Reasoning value={edge.reasoning} />
    </Section>
  );
}

/** Reasoning and stage findings for a selected mechanism glyph. */
export function MechanismScope({
  selection,
  context,
  showSpecReasoning,
}: {
  readonly selection: GlyphSelection;
  readonly context: ScopeContext;
  readonly showSpecReasoning: boolean;
}) {
  const step = context.step ?? null;
  if (selection.kind === "construct") {
    return step === "simulate" ? (
      <EntitySimulationChecks context={context} targetId={selection.glyph} />
    ) : null;
  }
  const edge = context.entities.edgeById.get(selection.id);
  const showReasoning =
    showSpecReasoning && edge !== undefined && edge.reasoning.text.trim().length > 0;
  return (
    <>
      {step === "simulate" && (
        <EntitySimulationChecks context={context} targetId={[selection.id, selection.glyph]} />
      )}
      {showReasoning && (
        <Section title="Relationship">
          <Reasoning value={edge.reasoning} />
        </Section>
      )}
    </>
  );
}
