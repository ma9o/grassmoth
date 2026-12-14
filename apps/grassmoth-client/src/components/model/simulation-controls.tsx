import { ALL_DRAWS, type DrawSelection } from "@/lib/hooks/use-visuals";
import type { DrawMode, SimulationView } from "@/lib/model-asset/simulation-view";

export const selectionOf = (view: SimulationView): DrawSelection =>
  view.mode === "all" ? ALL_DRAWS : { start: view.start, count: view.mode };

function drawModeLabel(mode: DrawMode, total: number): string {
  if (mode === "all") return `All ${total}`;
  if (mode === 1) return "One";
  return `${mode}`;
}

function Choice({
  pressed,
  onClick,
  children,
}: {
  readonly pressed: boolean;
  readonly onClick: () => void;
  readonly children: string;
}) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onClick}
      className="cursor-pointer rounded-[5px] px-2 py-0.5 text-[10.5px] font-medium text-muted-foreground transition-colors hover:text-foreground aria-pressed:bg-card aria-pressed:text-foreground aria-pressed:shadow-[0_1px_2px_rgba(15,23,42,0.08)]"
    >
      {children}
    </button>
  );
}

/** One shared control for the graph and every details chart of a simulation. */
export function SimulationControls({
  view,
  onChange,
  total,
  paired,
}: {
  readonly view: SimulationView;
  readonly onChange: (view: SimulationView) => void;
  readonly total: number;
  readonly paired: boolean;
}) {
  const page = view.mode === "all" ? total : view.mode;
  return (
    <div
      className="flex flex-wrap items-center gap-x-3 gap-y-1"
      role="group"
      aria-label="Shown draws"
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
          Draws
        </span>
        <div className="inline-flex items-center rounded-md border border-border/80 bg-surface-subtle p-0.5">
          {(["all", 24, 1] as const).map((mode) => (
            <Choice
              key={mode}
              pressed={view.mode === mode}
              onClick={() => onChange({ ...view, mode, start: 0 })}
            >
              {drawModeLabel(mode, total)}
            </Choice>
          ))}
        </div>
        {view.mode !== "all" && (
          <span className="flex items-center gap-1 font-mono text-[10.5px] tabular-nums text-muted-foreground">
            <button
              type="button"
              aria-label="Previous draws"
              disabled={view.start === 0}
              className="cursor-pointer rounded px-1 hover:bg-accent hover:text-foreground disabled:cursor-default disabled:opacity-30"
              onClick={() => onChange({ ...view, start: Math.max(0, view.start - page) })}
            >
              ←
            </button>
            {view.start + 1}
            {page > 1 ? `–${Math.min(view.start + page, total)}` : ""} of {total}
            <button
              type="button"
              aria-label="Next draws"
              disabled={view.start + page >= total}
              className="cursor-pointer rounded px-1 hover:bg-accent hover:text-foreground disabled:cursor-default disabled:opacity-30"
              onClick={() => onChange({ ...view, start: view.start + page })}
            >
              →
            </button>
          </span>
        )}
      </div>
      {paired && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] font-semibold tracking-wider text-muted-foreground uppercase">
            Arms
          </span>
          <div className="inline-flex items-center rounded-md border border-border/80 bg-surface-subtle p-0.5">
            {(
              [
                ["both", "Both"],
                ["reference", "Reference"],
                ["intervened", "Intervened"],
              ] as const
            ).map(([arms, label]) => (
              <Choice
                key={arms}
                pressed={view.arms === arms}
                onClick={() => onChange({ ...view, arms })}
              >
                {label}
              </Choice>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
