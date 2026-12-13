import { Maximize2, Minus, Plus } from "lucide-react";

interface DagZoomControlsProps {
  readonly zoom: number;
  readonly onZoomChange: (zoom: number) => void;
  /** Return to the zoom that fits the whole graph in its pane. */
  readonly onFit: () => void;
}

const CONTROL_BTN =
  "flex size-6.5 cursor-pointer items-center justify-center text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset";

export function DagZoomControls({ zoom, onZoomChange, onFit }: DagZoomControlsProps) {
  return (
    <div className="inline-flex items-center overflow-hidden rounded-lg border border-border/90 bg-card/95 shadow-[0_1px_4px_rgba(15,23,42,0.08)] backdrop-blur-xs divide-x divide-border/70">
      <button
        type="button"
        onClick={() => onZoomChange(zoom / 1.2)}
        className={CONTROL_BTN}
        title="Zoom out"
        aria-label="Zoom out"
      >
        <Minus className="size-3.5" aria-hidden="true" />
      </button>
      <span className="min-w-10 px-1.5 text-center font-mono text-[11px] font-medium tabular-nums text-foreground/80">
        {Math.round(zoom * 100)}%
      </span>
      <button
        type="button"
        onClick={() => onZoomChange(zoom * 1.2)}
        className={CONTROL_BTN}
        title="Zoom in"
        aria-label="Zoom in"
      >
        <Plus className="size-3.5" aria-hidden="true" />
      </button>
      <button
        type="button"
        onClick={onFit}
        className={CONTROL_BTN}
        title="Fit to pane"
        aria-label="Fit to pane"
      >
        <Maximize2 className="size-3" aria-hidden="true" />
      </button>
    </div>
  );
}
