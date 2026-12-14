import type {
  ActionId,
  CausalEdgeSpec,
  ConstructId,
  ConstructSpec,
  IndicatorId,
  IndicatorSpec,
  ModelSnapshot,
} from "@grassmoth/api-types";
import { recordedEntityFailures } from "./entity-findings";
import type { ScopeContext } from "./scope";

/** These selectors only arrange recorded findings for their owning entities. */
export function constructPresentation(context: ScopeContext, id: ConstructId) {
  const { modelSnapshot, entities } = context;
  const construct = entities.constructById.get(id);
  if (!construct) return null;
  const indicators = construct.indicators;

  return {
    modelSnapshot,
    entities,
    construct,
    indicators,
  };
}

export function indicatorPresentation(
  context: ScopeContext,
  id: IndicatorId,
  step: ActionId | null = context.step ?? null,
) {
  const indicator = context.entities.indicatorById.get(id);
  if (!indicator) return null;
  const profile = step === "fit" ? undefined : context.modelSnapshot.profile?.indicators[id];
  const compatibility =
    step === "prepare_data" ? undefined : context.modelSnapshot.fit_checks?.data.indicators[id];
  const audit =
    profile || compatibility
      ? {
          profile: profile?.profile ?? null,
          findings: [...(profile?.findings ?? []), ...(compatibility?.findings ?? [])],
        }
      : null;
  const likelihood = indicator.likelihood;
  const findings =
    audit?.findings.filter(
      (finding) => finding.kind === "not_evaluated" || finding.outcome === "failed",
    ) ?? [];
  return {
    indicator,
    audit,
    likelihood,
    findings,
  };
}

const IDENTIFICATION_STAGES: ReadonlySet<ActionId> = new Set(["edit_model", "model_diff"]);

/** Own recorded failures for the viewed stage; never judge diagnostic numbers here. */
export function entityFailures(
  modelSnapshot: ModelSnapshot,
  entity: ConstructSpec | CausalEdgeSpec | IndicatorSpec,
  step: ActionId | null = null,
): string[] {
  const identity = "observation" in entity ? entity.observation.id : entity.id;
  const showIdentification = step === null || IDENTIFICATION_STAGES.has(step);
  return [
    ...(recordedEntityFailures(modelSnapshot, step)[identity] ?? []),
    ...(showIdentification &&
    "dynamics" in entity &&
    modelSnapshot.identification?.treatments[entity.id]?.status === "not_identified"
      ? [`Identification against ★: ${entity.name}`]
      : []),
  ];
}
