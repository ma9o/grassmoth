"use client";

import { Maximize2, X } from "lucide-react";
import { type ReactNode, useId, useState } from "react";
import { DAY_MS, type Domain } from "./plot-geometry";
import { PlotNumberInput } from "./plot-number-input";

export interface ChartView {
  readonly height: number;
  readonly timeWindow: Domain | null;
}

const isoDay = (day: number, origin: string) =>
  new Date(Date.parse(origin) + day * DAY_MS).toISOString().slice(0, 10);
const dayOf = (iso: string, origin: string) =>
  (Date.parse(`${iso}T00:00:00Z`) - Date.parse(origin)) / DAY_MS;

/** Narrow a chart over time to a window, by calendar date when the axis has an origin. */
function WindowControls({
  domain,
  origin,
  value,
  onChange,
  label,
}: {
  readonly domain: Domain;
  readonly origin: string | null;
  readonly value: Domain | null;
  readonly onChange: (value: Domain | null) => void;
  readonly label: string;
}) {
  const [from, to] = value ?? domain;
  const fieldId = useId();
  const set = (next: Domain) => {
    if (next[0] < next[1]) onChange(next);
  };
  return (
    <div className="flex flex-wrap items-center gap-2.5 text-xs">
      {origin ? (
        <>
          <label
            htmlFor={`${fieldId}-from`}
            className="flex items-center gap-1.5 text-muted-foreground"
          >
            From
            <input
              id={`${fieldId}-from`}
              name="window-from"
              type="date"
              aria-label={`${label}: from`}
              className="rounded-md border border-border bg-card px-1.5 py-0.5 text-foreground"
              value={isoDay(from, origin)}
              onChange={(event) => {
                if (event.target.value) set([dayOf(event.target.value, origin), to]);
              }}
            />
          </label>
          <label
            htmlFor={`${fieldId}-to`}
            className="flex items-center gap-1.5 text-muted-foreground"
          >
            To
            <input
              id={`${fieldId}-to`}
              name="window-to"
              type="date"
              aria-label={`${label}: to`}
              className="rounded-md border border-border bg-card px-1.5 py-0.5 text-foreground"
              value={isoDay(to, origin)}
              onChange={(event) => {
                if (event.target.value) set([from, dayOf(event.target.value, origin)]);
              }}
            />
          </label>
        </>
      ) : (
        <>
          <label
            htmlFor={`${fieldId}-from`}
            className="flex items-center gap-1.5 text-muted-foreground"
          >
            From
            <PlotNumberInput
              id={`${fieldId}-from`}
              name="window-from"
              aria-label={`${label}: from`}
              className="w-20 rounded-md border border-border bg-card px-1.5 py-0.5 text-foreground"
              value={from}
              step="any"
              onValue={(next) => set([next, to])}
            />
          </label>
          <label
            htmlFor={`${fieldId}-to`}
            className="flex items-center gap-1.5 text-muted-foreground"
          >
            To
            <PlotNumberInput
              id={`${fieldId}-to`}
              name="window-to"
              aria-label={`${label}: to`}
              className="w-20 rounded-md border border-border bg-card px-1.5 py-0.5 text-foreground"
              value={to}
              step="any"
              onValue={(next) => set([from, next])}
            />
          </label>
        </>
      )}
      <button
        type="button"
        className="cursor-pointer rounded-md border border-border bg-surface-subtle px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-accent"
        onClick={() => onChange(null)}
      >
        Whole range
      </button>
    </div>
  );
}

/**
 * A chart with its caption. Expanding opens the same chart larger, where a chart over time
 * can also be narrowed to a window.
 */
export function ChartFigure({
  title,
  legend,
  note,
  noteInDialogOnly = false,
  height,
  timeline,
  children,
}: {
  readonly title: ReactNode;
  readonly legend?: ReactNode;
  readonly note?: string;
  /** Keep the note in the expanded dialog when a shared pane banner already carries it. */
  readonly noteInDialogOnly?: boolean;
  readonly height: number;
  /** The chart's time span, which enables narrowing it when expanded. */
  readonly timeline?: { readonly domain: Domain; readonly origin: string | null };
  readonly children: (view: ChartView) => ReactNode;
}) {
  const [expanded, setExpanded] = useState(false);
  const [timeWindow, setTimeWindow] = useState<Domain | null>(null);
  const name = typeof title === "string" ? title : "Chart";
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-1">
      <figcaption className="flex min-w-0 flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-[11px]">
        <span className="font-medium text-foreground/95">{title}</span>
        <span className="ml-auto flex flex-none items-center gap-1.5 text-[10px] text-muted-foreground">
          {legend}
          <button
            type="button"
            className="cursor-pointer rounded p-0.5 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
            aria-label={`Expand ${name}`}
            onClick={() => setExpanded(true)}
          >
            <Maximize2 className="size-3" aria-hidden="true" />
          </button>
        </span>
      </figcaption>
      {children({ height, timeWindow: null })}
      {note && !noteInDialogOnly && (
        <p className="m-0 text-[10px] leading-relaxed text-muted-foreground">{note}</p>
      )}
      {expanded && (
        <dialog
          ref={(dialog) => {
            if (dialog && !dialog.open) dialog.showModal();
          }}
          aria-label={name}
          className="fixed inset-4 z-50 m-auto w-[min(1100px,94vw)] max-w-none space-y-3 rounded-xl border border-border bg-card p-5 shadow-2xl backdrop:bg-slate-950/35 backdrop:backdrop-blur-[1px]"
          onCancel={() => setExpanded(false)}
        >
          <div className="flex items-center justify-between gap-3 border-b border-border/70 pb-2.5 text-sm">
            <span className="font-semibold text-foreground">{title}</span>
            <button
              type="button"
              autoFocus
              onClick={() => setExpanded(false)}
              className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-border bg-surface-subtle px-2.5 py-1 text-xs font-medium text-foreground transition-colors hover:bg-accent"
            >
              <X className="size-3.5" aria-hidden="true" />
              Close
            </button>
          </div>
          {timeline && (
            <WindowControls
              domain={timeline.domain}
              origin={timeline.origin}
              value={timeWindow}
              onChange={setTimeWindow}
              label={name}
            />
          )}
          {children({ height: 440, timeWindow })}
          {legend != null && <div className="text-xs text-muted-foreground">{legend}</div>}
          {note && <p className="m-0 text-xs leading-relaxed text-muted-foreground">{note}</p>}
        </dialog>
      )}
    </figure>
  );
}
