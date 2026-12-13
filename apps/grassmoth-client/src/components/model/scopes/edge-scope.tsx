import type { EdgeId } from "@grassmoth/api-types";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { Section } from "../scope-primitives";
import { Reasoning } from "./reasoning";

export function EdgeScope({
  context,
  id,
}: {
  readonly context: ScopeContext;
  readonly id: EdgeId;
}) {
  const edge = context.entities.edgeById.get(id);
  if (!edge) return null;
  return (
    <Section title="Relationship">
      <Reasoning value={edge.reasoning} />
    </Section>
  );
}
