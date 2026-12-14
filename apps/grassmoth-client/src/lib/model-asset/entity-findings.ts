import type {
  ActionId,
  ConstructId,
  EdgeId,
  IndicatorId,
  MechanismId,
  ModelSnapshot,
  ParameterId,
} from "@grassmoth/api-types";
import { indexModel } from "./entities";
import { ownLawUses } from "./laws";

type EntityFailureId = ConstructId | EdgeId | IndicatorId | MechanismId;
type EntityFailureMap = Readonly<Partial<Record<EntityFailureId, readonly string[]>>>;

const cache = new WeakMap<ModelSnapshot, Map<string, EntityFailureMap>>();

function parameterConvergenceMessages(
  modelSnapshot: ModelSnapshot,
  parameters: readonly ParameterId[],
): readonly string[] {
  return (modelSnapshot.fit?.convergence.findings ?? []).flatMap((finding) =>
    finding.kind === "evaluated" &&
    finding.outcome === "failed" &&
    typeof finding.subject !== "string" &&
    "parameter" in finding.subject &&
    parameters.includes(finding.subject.parameter.parameter_id)
      ? [
          `${finding.code === "fit_mixing" ? "Mixing advisory" : "Parameter convergence"}: ${finding.subject.label}`,
        ]
      : [],
  );
}

function latentConvergenceMessages(
  modelSnapshot: ModelSnapshot,
  constructId: ConstructId,
): readonly string[] {
  return (modelSnapshot.fit?.convergence.findings ?? []).flatMap((finding) =>
    typeof finding.subject !== "string" &&
    "state" in finding.subject &&
    finding.subject.state.id === constructId &&
    (finding.kind === "not_evaluated" || finding.outcome === "failed")
      ? [
          `${finding.code === "fit_mixing" ? "Mixing advisory" : "Latent convergence"}: ${finding.subject.label}`,
        ]
      : [],
  );
}

function simulationFailureMap(modelSnapshot: ModelSnapshot): EntityFailureMap {
  const byId = new Map<EntityFailureId, string[]>();
  for (const finding of modelSnapshot.simulation?.findings ?? []) {
    if (finding.kind !== "evaluated" || finding.outcome !== "failed") continue;
    const target = finding.subject.target;
    if (typeof target === "string") continue;
    const list = byId.get(target.id) ?? [];
    const note = finding.evidence.map((item) => item.band_label || item.note).join("; ");
    list.push(`${finding.code}${note ? `: ${note}` : ""}`);
    byId.set(target.id, list);
  }
  return Object.fromEntries(byId);
}

function prepareDataFailureMap(modelSnapshot: ModelSnapshot): EntityFailureMap {
  const entities = indexModel(modelSnapshot.dynamical_model_spec);
  return Object.fromEntries(
    entities.indicators.map((indicator) => {
      const issues = modelSnapshot.profile?.indicators[indicator.observation.id]?.findings ?? [];
      const failed = issues.filter(
        (finding) => finding.kind === "not_evaluated" || finding.outcome === "failed",
      );
      return [
        indicator.observation.id,
        failed.length > 0 ? [`Data quality: ${indicator.observation.name}`] : [],
      ];
    }),
  );
}

function fitFailureMap(modelSnapshot: ModelSnapshot, includeProfile: boolean): EntityFailureMap {
  const entities = indexModel(modelSnapshot.dynamical_model_spec);
  const indicators = Object.fromEntries(
    entities.indicators.map((indicator) => {
      const issues = [
        ...(includeProfile
          ? (modelSnapshot.profile?.indicators[indicator.observation.id]?.findings ?? [])
          : []),
        ...(modelSnapshot.fit_checks?.data.indicators[indicator.observation.id]?.findings ?? []),
      ];
      return [
        indicator.observation.id,
        [
          ...parameterConvergenceMessages(
            modelSnapshot,
            ownLawUses(indicator).map((use) => use.parameterId),
          ),
          ...(issues.some(
            (finding) => finding.kind === "not_evaluated" || finding.outcome === "failed",
          )
            ? [`Data quality: ${indicator.observation.name}`]
            : []),
        ],
      ];
    }),
  );
  const edges = Object.fromEntries(
    entities.edges.map((edge) => [
      edge.id,
      [
        ...new Set(
          parameterConvergenceMessages(
            modelSnapshot,
            ownLawUses(edge).map((use) => use.parameterId),
          ),
        ),
      ],
    ]),
  );
  const constructs = Object.fromEntries(
    entities.constructs.map((construct) => [
      construct.id,
      [
        ...new Set([
          ...parameterConvergenceMessages(
            modelSnapshot,
            ownLawUses(construct).map((use) => use.parameterId),
          ),
          ...latentConvergenceMessages(modelSnapshot, construct.id),
        ]),
      ],
    ]),
  );
  return { ...indicators, ...edges, ...constructs };
}

/**
 * Format retained verdicts strictly at their own owning entity, scoped to the viewed stage.
 * A node shows only its own findings — never bubbled up from child indicators or incident edges.
 */
export function recordedEntityFailures(
  modelSnapshot: ModelSnapshot,
  step: ActionId | null = null,
): EntityFailureMap {
  const key = step ?? "default";
  let byStep = cache.get(modelSnapshot);
  if (!byStep) {
    byStep = new Map();
    cache.set(modelSnapshot, byStep);
  }
  const cached = byStep.get(key);
  if (cached) return cached;

  let result: EntityFailureMap;
  switch (step) {
    case "simulate": {
      result = simulationFailureMap(modelSnapshot);
      break;
    }
    case "prepare_data": {
      result = prepareDataFailureMap(modelSnapshot);
      break;
    }
    case "edit_model":
    case "model_diff":
    case "data_diff": {
      result = {};
      break;
    }
    case "fit": {
      result = fitFailureMap(modelSnapshot, false);
      break;
    }
    case null: {
      result = fitFailureMap(modelSnapshot, true);
      break;
    }
  }
  byStep.set(key, result);
  return result;
}
