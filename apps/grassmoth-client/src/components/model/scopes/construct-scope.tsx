import type { ConstructId } from "@grassmoth/api-types";
import { constructPresentation } from "@/lib/model-asset/inspector";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { humanize } from "@/lib/model-asset/selection";
import { Callout, KeyValue, Prose, Section, StatusIcon } from "../scope-primitives";
import { SimulatedHistory } from "./law-sections";
import { Reasoning } from "./reasoning";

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
  const latent = modelSnapshot.fit?.inference_diagnostics?.per_latent?.find(
    (item) => item.subject.id === id,
  );
  const finding = modelSnapshot.identification?.treatments[id];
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
      <SimulatedHistory context={context} id={id} kind="states" />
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
      {latent && (
        <Section title="Latent convergence">
          <Prose>
            Worst chain diagnostics across {latent.coordinates} unobserved time coordinates of{" "}
            {latent.label}.
          </Prose>
          <KeyValue
            rows={[
              ["Maximum R-hat", latent.r_hat?.toPrecision(4) ?? "Unavailable"],
              ["Minimum bulk ESS", latent.ess_bulk?.toPrecision(4) ?? "Unavailable"],
              ["Minimum tail ESS", latent.ess_tail?.toPrecision(4) ?? "Unavailable"],
              ["Maximum mean MCSE", latent.mcse_mean?.toPrecision(4) ?? "Unavailable"],
            ]}
          />
        </Section>
      )}
    </>
  );
}
