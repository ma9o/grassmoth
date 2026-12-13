import type { IndicatorId } from "@grassmoth/api-types";
import { indicatorPresentation } from "@/lib/model-asset/inspector";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { formatFillNull, humanize } from "@/lib/model-asset/selection";
import { measurementScale } from "@/lib/model-asset/value-scale";
import { Hint, KeyValue, Section, StatusIcon } from "../scope-primitives";
import { SimulatedHistory } from "./law-sections";
import { Reasoning } from "./reasoning";
import { ObservationPlots, ObservedProfile } from "./recorded-history";

export function IndicatorScope({
  context,
  id,
}: {
  readonly context: ScopeContext;
  readonly id: IndicatorId;
}) {
  const scope = indicatorPresentation(context, id);
  if (!scope) return null;
  const { indicator, audit, likelihood, findings } = scope;
  const metadata = context.modelSnapshot.metadata;
  const preparation = metadata?.preparation.variables.find(
    (variable) => variable.observation.id === id,
  );
  const empirical = context.modelSnapshot.profile?.indicators[id]?.profile;
  const scale = measurementScale(indicator.observation.measurement);
  return (
    <>
      <SimulatedHistory context={context} id={id} kind="indicators" />
      {preparation && (
        <Section title="Observations" wide>
          <ObservationPlots modelSnapshot={context.modelSnapshot} id={id} />
          {empirical && (
            <>
              <ObservedProfile
                modelSnapshot={context.modelSnapshot}
                id={id}
                profile={empirical}
                scale={scale}
              />
              <Hint>
                Every prepared value as a dot over the interquartile box; the bar is the median and
                the diamond the mean.
              </Hint>
            </>
          )}
        </Section>
      )}
      {audit && (
        <Section title="Validation">
          {findings.map((finding) => (
            <div key={finding.code} className="flex items-start gap-2">
              <StatusIcon
                status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"}
              />
              <Hint issue>{finding.kind === "evaluated" ? finding.evidence : finding.detail}</Hint>
            </div>
          ))}
          <details>
            <summary className="cursor-pointer text-muted-foreground">All checks</summary>
            <ul className="mt-2 space-y-2">
              {audit.findings.map((finding) => (
                <li key={finding.code} className="flex items-center gap-2">
                  <StatusIcon
                    status={finding.kind === "evaluated" ? finding.outcome : "not_evaluated"}
                  />
                  <span>{humanize(finding.code)}</span>
                </li>
              ))}
            </ul>
          </details>
        </Section>
      )}
      {preparation && (
        <Section title="Data preparation">
          <Hint>{preparation.extraction.how_to_measure}</Hint>
          <KeyValue
            rows={[
              ["Extraction", preparation.extraction.kind],
              [
                "Source columns",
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
        </Section>
      )}
      <Section title="Measurement">
        <Reasoning value={indicator.reasoning} />
        <details>
          <summary className="cursor-pointer text-muted-foreground">Measurement settings</summary>
          <div className="mt-2">
            <KeyValue
              rows={[
                ["Type", indicator.observation.measurement.dtype],
                ...(scale.kind === "levels"
                  ? ([["Levels", scale.labels.join(", ")]] as const)
                  : []),
                ["Aggregation", indicator.observation.aggregation],
                [
                  "Window",
                  indicator.observation.observation_window ??
                    context.modelSnapshot.dynamical_model_spec?.time.step,
                ],
                ["Polarity", indicator.construct_polarity],
                ...(likelihood
                  ? ([
                      ["Likelihood", likelihood.law.distribution],
                      ["Standardized", likelihood.standardized ? "Yes" : "No"],
                    ] as const)
                  : []),
              ]}
            />
          </div>
        </details>
      </Section>
    </>
  );
}
