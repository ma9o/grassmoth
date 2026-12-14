import type { IndicatorAudit, IndicatorId, IndicatorSpec } from "@grassmoth/api-types";
import { Check } from "lucide-react";
import { indicatorPresentation } from "@/lib/model-asset/inspector";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { formatFillNull, humanize } from "@/lib/model-asset/selection";
import { measurementScale } from "@/lib/model-asset/value-scale";
import { Hint, KeyValue, Section, StatusIcon } from "../scope-primitives";
import { EntitySimulationChecks } from "../simulation-evidence";
import { SimulatedHistory } from "./law-sections";
import { Reasoning } from "./reasoning";
import { ObservationPlots } from "./recorded-history";

function ValidationBlock({
  audit,
  findings,
}: {
  readonly audit: IndicatorAudit;
  readonly findings: IndicatorAudit["findings"];
}) {
  const passedCount = audit.findings.filter(
    (finding) => finding.kind === "evaluated" && finding.outcome === "passed",
  ).length;
  return (
    <div className="space-y-1.5">
      {findings.map((finding) => (
        <div key={finding.code} className="flex items-start gap-1.5">
          <StatusIcon status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"} />
          <Hint issue>{finding.kind === "evaluated" ? finding.evidence : finding.detail}</Hint>
        </div>
      ))}
      {passedCount > 0 && (
        <details>
          <summary className="flex cursor-pointer items-center gap-1.5 text-[10.5px] text-muted-foreground hover:text-foreground">
            <Check className="size-3.5 shrink-0 text-success" aria-hidden="true" />
            <span>
              {passedCount} {passedCount === 1 ? "check" : "checks"} passed
            </span>
          </summary>
          <ul className="mt-1.5 space-y-1 pl-1">
            {audit.findings.map((finding) => (
              <li key={finding.code} className="flex items-center gap-1.5 text-[11px]">
                <StatusIcon
                  status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"}
                />
                <span>{humanize(finding.code)}</span>
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}

function measurementMetaLine(
  indicator: IndicatorSpec,
  step: string | null | undefined,
  standardized: boolean,
): string {
  const windowLabel = indicator.observation.observation_window ?? step;
  return [
    indicator.observation.measurement.dtype,
    indicator.observation.aggregation,
    windowLabel,
    indicator.construct_polarity,
    standardized ? "standardized" : null,
  ]
    .flatMap((part) => (part ? [part] : []))
    .join(" · ");
}

export function IndicatorScope({
  context,
  id,
}: {
  readonly context: ScopeContext;
  readonly id: IndicatorId;
}) {
  const step = context.step ?? null;
  const scope = indicatorPresentation(context, id, step);
  if (!scope) return null;
  const { indicator, audit, likelihood, findings } = scope;

  if (step === "simulate") {
    return (
      <>
        <SimulatedHistory context={context} id={id} kind="indicators" />
        <EntitySimulationChecks context={context} targetId={id} />
      </>
    );
  }

  const metadata = step === "prepare_data" ? context.modelSnapshot.metadata : null;
  const preparation = metadata?.preparation.variables.find(
    (variable) => variable.observation.id === id,
  );
  const scale = measurementScale(indicator.observation.measurement);
  const metaLine = measurementMetaLine(
    indicator,
    context.modelSnapshot.dynamical_model_spec?.time.step,
    likelihood?.standardized === true,
  );
  return (
    <>
      {step === "prepare_data" && (preparation !== undefined || audit !== null) && (
        <Section title="Observations" wide={preparation !== undefined}>
          {audit && <ValidationBlock audit={audit} findings={findings} />}
          {preparation && <ObservationPlots modelSnapshot={context.modelSnapshot} id={id} />}
        </Section>
      )}
      {step === "fit" && audit !== null && audit.findings.length > 0 && (
        <Section title="Data compatibility">
          <ValidationBlock audit={audit} findings={findings} />
        </Section>
      )}
      <Section title="Measurement">
        <p className="m-0 font-mono text-[10px] text-muted-foreground">{metaLine}</p>
        {scale.kind === "levels" && (
          <p className="m-0 text-[10.5px] text-muted-foreground">
            Levels: {scale.labels.join(", ")}
          </p>
        )}
        <Reasoning value={indicator.reasoning} />
        {preparation && (
          <div className="space-y-1.5 border-t border-border/50 pt-1.5">
            <Hint>{preparation.extraction.how_to_measure}</Hint>
            <KeyValue
              rows={[
                ["Extraction", preparation.extraction.kind],
                [
                  "Source",
                  (preparation.extraction.kind === "recorded"
                    ? [
                        preparation.extraction.value_column,
                        preparation.extraction.anchor_column,
                        preparation.extraction.support_start_column,
                        preparation.extraction.support_end_column,
                      ]
                    : preparation.extraction.source_columns
                  ).join(", "),
                ],
                ...(preparation.extraction.kind === "computed"
                  ? [["Null filling", formatFillNull(preparation.extraction)] as const]
                  : []),
              ]}
            />
          </div>
        )}
      </Section>
    </>
  );
}
