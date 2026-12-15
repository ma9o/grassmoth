import type { ConstructId, ConvergenceReport } from "@grassmoth/api-types";
import { constructPresentation } from "@/lib/model-asset/inspector";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { humanize } from "@/lib/model-asset/selection";
import { Callout, Hint, KeyValue, Prose, Section, StatusIcon } from "../scope-primitives";
import { EntitySimulationChecks } from "../simulation-evidence";
import { SimulatedHistory } from "./law-sections";
import { PreparedPanelTable } from "./prepared-panel";
import { Reasoning } from "./reasoning";

type ConvergenceFinding = ConvergenceReport["findings"][number];

function latentFindingText(item: ConvergenceFinding): string {
  if (item.kind !== "evaluated") {
    if (typeof item.subject !== "string") {
      for (const prefix of [`${item.subject.label}:`, `${humanize(item.subject.label)}:`]) {
        if (item.detail.startsWith(prefix)) return item.detail.slice(prefix.length).trim();
      }
    }
    return item.detail;
  }
  if (item.code === "fit_mixing") return item.evidence.note;
  return humanize(item.evidence.criterion);
}

function latentFindingStatus(
  item: ConvergenceFinding,
): "passed" | "failed" | "warning" | "not_evaluated" {
  if (item.code === "fit_mixing") return "warning";
  return item.kind === "evaluated" ? item.outcome : "not_evaluated";
}

function PreparedConstructIndicators({
  context,
  id,
}: {
  readonly context: ScopeContext;
  readonly id: ConstructId;
}) {
  const construct = context.entities.constructById.get(id);
  if (!construct) return null;
  return (
    <PreparedPanelTable
      context={context}
      indicatorIds={construct.indicators.map((indicator) => indicator.observation.id)}
      showConstruct={false}
      title="Prepared indicators"
      emptyText="No observations prepared for this construct."
    />
  );
}

export function ConstructScope({
  context,
  id,
}: {
  readonly context: ScopeContext;
  readonly id: ConstructId;
}) {
  const scope = constructPresentation(context, id);
  if (!scope) return null;
  const { modelSnapshot, construct } = scope;
  const step = context.step ?? null;

  if (step === "simulate") {
    return (
      <>
        <SimulatedHistory context={context} id={id} kind="states" />
        <EntitySimulationChecks context={context} targetId={id} />
      </>
    );
  }
  if (step === "prepare_data") {
    return <PreparedConstructIndicators context={context} id={id} />;
  }

  const latent = modelSnapshot.fit?.inference_diagnostics?.per_latent?.find(
    (item) => item.subject.id === id,
  );
  const latentFindings = (modelSnapshot.fit?.convergence.findings ?? []).filter(
    (item) =>
      typeof item.subject !== "string" && "state" in item.subject && item.subject.state.id === id,
  );
  const showIdentification = step !== "fit";
  const finding = showIdentification ? modelSnapshot.identification?.treatments[id] : undefined;
  const notIdentified = finding?.status === "not_identified" ? finding : null;
  const marginalized =
    finding?.status === "identified" && finding.marginalized_confounders.length > 0
      ? finding.marginalized_confounders
      : [];
  const explanations = notIdentified
    ? modelSnapshot.question_checks?.findings.filter(
        (item) =>
          item.code === "identification" &&
          "target" in item.subject &&
          item.subject.target.id === id,
      )
    : undefined;
  const namesFor = (ids: readonly ConstructId[]) =>
    context.entities.constructs
      .filter((entity) => ids.includes(entity.id))
      .map((entity) => humanize(entity.name))
      .join(", ");
  const hasReasoning = construct.reasoning.text.trim().length > 0;
  return (
    <>
      {(hasReasoning || notIdentified !== null || marginalized.length > 0) && (
        <Section title="Structure">
          {notIdentified && (
            <Callout tone="bad">
              <div className="flex items-start gap-1.5">
                <StatusIcon status="failed" label="Not identified" />
                <span>
                  {namesFor(notIdentified.confounders)} confound this treatment under the current
                  design.
                </span>
              </div>
              {explanations?.map((item, index) => (
                // eslint-disable-next-line react/no-array-index-key -- findings on one target share code and subject, so position is their identity
                <p key={index} className="mt-1.5 mb-0">
                  {item.kind === "evaluated" ? item.evidence : item.detail}
                </p>
              ))}
            </Callout>
          )}
          {marginalized.length > 0 && (
            <p className="m-0 text-[11px] text-muted-foreground">
              Marginalizes {namesFor(marginalized)}.
            </p>
          )}
          {hasReasoning && <Reasoning value={construct.reasoning} />}
        </Section>
      )}
      {(latent !== undefined || latentFindings.length > 0) && (
        <Section title="Latent convergence">
          {latentFindings.map((item, index) => (
            // eslint-disable-next-line react/no-array-index-key -- findings on one latent share subject, so position disambiguates
            <div key={`${item.code}-${index}`} className="flex items-start gap-1.5">
              <StatusIcon status={latentFindingStatus(item)} />
              <Hint issue={item.kind === "evaluated" && item.outcome === "failed"}>
                {item.code === "fit_mixing" && "Mixing advisory: "}
                {latentFindingText(item)}
              </Hint>
            </div>
          ))}
          {latent && (
            <>
              <Prose>
                Worst chain diagnostics across {latent.coordinates} unobserved time coordinates.
              </Prose>
              <KeyValue
                rows={[
                  ["Maximum R-hat", latent.r_hat?.toPrecision(4) ?? "Unavailable"],
                  ["Minimum bulk ESS", latent.ess_bulk?.toPrecision(4) ?? "Unavailable"],
                  ["Minimum tail ESS", latent.ess_tail?.toPrecision(4) ?? "Unavailable"],
                  ["Maximum mean MCSE", latent.mcse_mean?.toPrecision(4) ?? "Unavailable"],
                ]}
              />
            </>
          )}
        </Section>
      )}
    </>
  );
}
