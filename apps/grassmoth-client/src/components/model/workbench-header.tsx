"use client";

import type { ActionId, ModelDiffOutput, ModelSnapshot } from "@grassmoth/api-types";
import Link from "next/link";
import type { SimulationView } from "@/lib/model-asset/simulation-view";
import type { TimelineComparison } from "@/lib/model-asset/timeline-comparison";
import { ComparisonPreview } from "./comparison-preview";
import { SimulationControls } from "./simulation-controls";
import { PaneToggle } from "./workbench-panes";

export function WorkbenchHeader({
  workspaceId,
  question,
}: {
  readonly workspaceId: string;
  readonly question?: string | undefined;
}) {
  return (
    <header className="flex flex-none flex-wrap items-center gap-x-2.5 gap-y-1 border-b border-border/80 bg-card px-4 py-2">
      <Link
        href="/"
        className="inline-flex flex-none items-center gap-1.5 text-[13px] font-semibold tracking-tight text-foreground transition-colors hover:text-foreground/75"
      >
        <span aria-hidden="true" className="size-2 rounded-full bg-primary/80" />
        Grassmoth
      </Link>
      <span aria-hidden="true" className="flex-none text-border">
        /
      </span>
      <span className="flex-none rounded-md border border-border/80 bg-surface-subtle px-2 py-0.5 font-mono text-[10.5px] font-medium tracking-wider text-muted-foreground">
        {workspaceId}
      </span>
      {question !== undefined && (
        <div className="min-w-0 flex-1 border-border/70 text-[12.5px] leading-snug text-foreground/90 lg:border-l lg:pl-3">
          {question}
        </div>
      )}
    </header>
  );
}

export function GraphPaneHeader({
  step,
  simulationResult,
  simulationView,
  onSimulationView,
  playhead,
  activeComparison,
  comparedReport,
  onRetainPreview,
  onEndPreview,
  onToggleComparison,
  onDismissComparison,
}: {
  readonly step: ActionId | null;
  readonly simulationResult: ModelSnapshot["simulation"];
  readonly simulationView: SimulationView;
  readonly onSimulationView: (view: SimulationView) => void;
  readonly playhead: number;
  readonly activeComparison: (TimelineComparison & { readonly pinned: boolean }) | null;
  readonly comparedReport: ModelDiffOutput | null | undefined;
  readonly onRetainPreview: () => void;
  readonly onEndPreview: () => void;
  readonly onToggleComparison: () => void;
  readonly onDismissComparison: () => void;
}) {
  return (
    <div className="flex min-h-10 flex-none flex-wrap items-center gap-2 border-b border-border/80 bg-surface-subtle/80 px-3.5 py-1">
      <h1 className="mr-auto text-[12.5px] font-semibold tracking-[-0.01em] text-foreground">
        Causal model
      </h1>
      {step === "simulate" && simulationResult && !activeComparison && (
        <SimulationControls
          view={simulationView}
          onChange={onSimulationView}
          total={simulationResult.evidence.draws}
          paired={simulationResult.evidence.arms.kind === "paired"}
        />
      )}
      {activeComparison ? (
        <ComparisonPreview
          playhead={playhead}
          comparison={activeComparison}
          report={comparedReport}
          onRetainPreview={onRetainPreview}
          onEndPreview={onEndPreview}
          onToggle={onToggleComparison}
          onDismiss={onDismissComparison}
        />
      ) : null}
      <PaneToggle title="causal model" />
    </div>
  );
}
