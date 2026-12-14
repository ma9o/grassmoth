import type { ConvergenceReport } from "@grassmoth/api-types";
import { Check } from "lucide-react";
import type { ComponentProps } from "react";
import { ChainLegend, StepSizeChart } from "@/components/charts/chain-charts";
import { useInferenceReport } from "@/lib/hooks/use-inference-report";
import { presentEntries } from "@/lib/model-accessors";
import { parameterOwner } from "@/lib/model-asset/entities";
import type { ScopeContext } from "@/lib/model-asset/scope";
import { type EntitySelection, humanize } from "@/lib/model-asset/selection";
import { formatSignificant } from "@/lib/utils/format";
import { Hint, KeyValue, OwnerLink, Section, StatusIcon } from "../scope-primitives";
import { FitCalibration } from "./fit-calibration";
import { PosteriorPairs } from "./law-sections";

type ConvergenceFinding = ConvergenceReport["findings"][number];

interface FitCheckItem {
  readonly key: string;
  readonly label: string;
  readonly status: ComponentProps<typeof StatusIcon>["status"];
  readonly detail: string;
  readonly selection: EntitySelection | null;
}

function convergenceStatus(item: ConvergenceFinding): FitCheckItem["status"] {
  if (item.code === "fit_mixing") return "warning";
  return item.kind === "evaluated" ? item.outcome : "not_evaluated";
}

function convergenceSelection(
  context: ScopeContext,
  subject: ConvergenceFinding["subject"],
): EntitySelection | null {
  if (typeof subject === "string") return null;
  if ("state" in subject) return { kind: "construct", id: subject.state.id };
  if ("parameter" in subject) {
    return parameterOwner(context.entities, subject.parameter.parameter_id)?.selection ?? null;
  }
  return null;
}

function convergenceLabel(subject: ConvergenceFinding["subject"], code: string): string {
  if (typeof subject === "string") return humanize(code);
  return humanize(subject.label);
}

function stripSubjectPrefix(detail: string, subject: ConvergenceFinding["subject"]): string {
  if (typeof subject === "string") return detail;
  for (const prefix of [`${subject.label}:`, `${humanize(subject.label)}:`]) {
    if (detail.startsWith(prefix)) return detail.slice(prefix.length).trim();
  }
  return detail;
}

function convergenceDetail(item: ConvergenceFinding): string {
  if (item.kind === "evaluated") {
    return item.code === "fit_mixing" ? item.evidence.note : humanize(item.evidence.criterion);
  }
  return stripSubjectPrefix(item.detail, item.subject);
}

function convergenceItems(context: ScopeContext): readonly FitCheckItem[] {
  const findings = context.modelSnapshot.fit?.convergence.findings ?? [];
  return findings.map(
    (item, index): FitCheckItem => ({
      key: `conv:${item.code}:${index}`,
      label: convergenceLabel(item.subject, item.code),
      status: convergenceStatus(item),
      detail: convergenceDetail(item),
      selection: convergenceSelection(context, item.subject),
    }),
  );
}

function fitCheckItems(context: ScopeContext): readonly FitCheckItem[] {
  const checks = context.modelSnapshot.fit_checks;
  if (!checks) return [];
  const preflight = checks.preflight.map(
    (item): FitCheckItem => ({
      key: `preflight:${item.code}:${item.subject}`,
      label: humanize(item.code),
      status: item.kind === "evaluated" ? item.outcome : "not_evaluated",
      detail: item.kind === "evaluated" ? item.evidence : item.detail,
      selection: null,
    }),
  );
  const question = checks.question.findings.map((item): FitCheckItem => {
    const subject = item.subject;
    return {
      key: `question:${item.code}:${JSON.stringify(subject)}`,
      label: "outcome" in subject ? "Outcome" : `Core query · ${humanize(item.code)}`,
      status: item.kind === "evaluated" ? item.outcome : "not_evaluated",
      detail: item.kind === "evaluated" ? item.evidence : item.detail,
      selection: null,
    };
  });
  const panelData = checks.data.findings.map(
    (item): FitCheckItem => ({
      key: `data:${item.code}`,
      label: `Data · ${humanize(item.code)}`,
      status: item.kind === "evaluated" ? item.outcome : "not_evaluated",
      detail: item.kind === "evaluated" ? item.evidence : item.detail,
      selection: null,
    }),
  );
  const indicatorData = presentEntries(checks.data.indicators).flatMap(([id, audit]) => {
    const name = humanize(context.entities.indicatorById.get(id)?.observation.name ?? id);
    return audit.findings.map(
      (item): FitCheckItem => ({
        key: `ind:${id}:${item.code}`,
        label: name,
        status: item.kind === "evaluated" ? item.outcome : "not_evaluated",
        detail: item.kind === "evaluated" ? item.evidence : item.detail,
        selection: { kind: "indicator", id },
      }),
    );
  });
  return [...preflight, ...question, ...panelData, ...indicatorData];
}

function FitCheckRow({
  item,
  onSelect,
}: {
  readonly item: FitCheckItem;
  readonly onSelect: (selection: EntitySelection) => void;
}) {
  const { selection } = item;
  return (
    <p className="m-0 flex items-start gap-1.5 text-[11px] leading-snug">
      <StatusIcon status={item.status} />
      <span>
        {selection ? (
          <OwnerLink onClick={() => onSelect(selection)}>{item.label}</OwnerLink>
        ) : (
          <span className="font-medium text-foreground">{item.label}</span>
        )}
        : <span className="text-muted-foreground">{item.detail}</span>
      </span>
    </p>
  );
}

/** Single model-wide owner for fit convergence, preflight, question, and data compatibility checks. */
function FitChecksSection({ context }: { readonly context: ScopeContext }) {
  const all = [...convergenceItems(context), ...fitCheckItems(context)];
  if (all.length === 0) return null;
  const attention = all.filter((item) => item.status !== "passed");
  const passed = all.filter((item) => item.status === "passed");
  return (
    <Section title="Checks & convergence" wide={attention.length > 0}>
      {attention.map((item) => (
        <FitCheckRow key={item.key} item={item} onSelect={context.select} />
      ))}
      {passed.length > 0 && (
        <details>
          <summary className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted-foreground hover:text-foreground">
            <Check className="size-3.5 shrink-0 text-success" aria-hidden="true" />
            <span>
              {passed.length} {passed.length === 1 ? "check" : "checks"} passed
            </span>
          </summary>
          <div className="mt-1.5 space-y-1.5 pl-1">
            {passed.map((item) => (
              <FitCheckRow key={item.key} item={item} onSelect={context.select} />
            ))}
          </div>
        </details>
      )}
    </Section>
  );
}

/** Model-wide fitted evidence; individual laws own their chains. */
export function FitDetails({ context }: { readonly context: ScopeContext }) {
  const fit = context.modelSnapshot.fit;
  const detail = useInferenceReport(context.modelSnapshot);
  if (!fit) {
    return (
      <Section title="Fit">
        <Hint>No inference report recorded at this version.</Hint>
      </Section>
    );
  }
  const report = fit;
  const plot = detail.data?.detail;
  const mcmc = report.inference_diagnostics;
  const diagnostics = report.inference_metadata.sampler_diagnostics;
  const gibbs = diagnostics?.method === "mpgibbs" ? diagnostics : null;
  const nuts = diagnostics?.method === "nuts_da" ? diagnostics : null;
  const weights = gibbs?.path_weights;
  const stages = weights?.filters.map((stage, index) => ({
    label: `Step ${index}`,
    weights: stage,
  }));
  const lowestWeightStages = stages
    ?.toSorted(
      (left, right) =>
        (left.weights.metrics.ess_fraction?.mean ?? Infinity) -
        (right.weights.metrics.ess_fraction?.mean ?? Infinity),
    )
    .slice(0, 8);
  return (
    <>
      <FitChecksSection context={context} />
      <FitCalibration context={context} />
      {nuts && (
        <Section title="Hamiltonian transitions">
          <KeyValue
            rows={[
              ["Divergences", String(nuts.divergences)],
              ["Mean acceptance", formatSignificant(nuts.mean_accept_prob)],
              ["Mean leapfrog steps", formatSignificant(nuts.mean_num_steps)],
              [
                "Final step sizes",
                nuts.final_step_size.map((size) => formatSignificant(size)).join(", "),
              ],
              [
                "Tree depth limit reached",
                nuts.max_tree_depth_fraction === null
                  ? "Fixed trajectory"
                  : formatSignificant(nuts.max_tree_depth_fraction),
              ],
            ]}
          />
        </Section>
      )}
      {weights && lowestWeightStages && (
        <Section title="Particle weights">
          <Hint>{humanize(weights.phase)} · lowest 8 stages by particle ESS fraction</Hint>
          <KeyValue
            rows={lowestWeightStages.map((stage) => [
              stage.label,
              `${stage.weights.candidates} candidates · ESS fraction ${
                stage.weights.metrics.ess_fraction?.mean == null
                  ? "Unavailable"
                  : formatSignificant(stage.weights.metrics.ess_fraction.mean)
              }`,
            ])}
          />
        </Section>
      )}
      {(gibbs ?? plot?.final_latent_delta) && (
        <Section title="Latent mixing" wide>
          <KeyValue
            rows={[
              ["Latent moves accepted", gibbs?.latent_update_fraction],
              ["Latent coordinates frozen", gibbs?.latent_frozen_fraction],
              ["Mean latent move", gibbs?.latent_move_rms_mean],
            ]
              .filter((row): row is [string, number] => typeof row[1] === "number")
              .map(([label, value]): [string, string] => [label, formatSignificant(value)])}
          />
          {plot && <StepSizeChart detail={plot} />}
          {typeof mcmc?.num_chains === "number" && <ChainLegend chains={mcmc.num_chains} />}
        </Section>
      )}
      <PosteriorPairs context={context} />
    </>
  );
}
