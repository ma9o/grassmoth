import { Check, CircleDashed, TriangleAlert, X } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";

const STATUS_PRESENTATION = {
  passed: { icon: Check, className: "text-success", label: "Passed" },
  error: { icon: X, className: "text-destructive", label: "Error" },
  failed: { icon: X, className: "text-destructive", label: "Failed" },
  warning: { icon: TriangleAlert, className: "text-warning-foreground", label: "Warning" },
  not_evaluated: { icon: CircleDashed, className: "text-muted-foreground", label: "Not evaluated" },
};

export function StatusIcon({
  status,
  label,
}: {
  readonly status: keyof typeof STATUS_PRESENTATION;
  readonly label?: string;
}) {
  const { icon: Icon, className, label: description } = STATUS_PRESENTATION[status];
  return (
    <Tooltip>
      <TooltipTrigger
        render={<span role="img" aria-label={label ?? description} tabIndex={0} />}
        className={cn(
          "inline-flex shrink-0 rounded-sm outline-none focus-visible:ring-2 focus-visible:ring-ring",
          className,
        )}
      >
        <Icon className="size-3.5" aria-hidden="true" />
      </TooltipTrigger>
      <TooltipContent>{label ?? description}</TooltipContent>
    </Tooltip>
  );
}

/** A titled group of recorded findings. */
export function Section({
  title,
  wide = false,
  children,
}: {
  readonly title: string;
  readonly wide?: boolean;
  readonly children: ReactNode;
}) {
  return (
    <section
      aria-label={title}
      data-wide={wide || undefined}
      className="flex min-w-0 flex-none flex-col gap-2 rounded-lg border border-border/80 bg-card px-3 py-2.5 shadow-[0_1px_2px_rgba(15,23,42,0.03)]"
    >
      <div className="flex flex-none items-center justify-between gap-2 border-b border-border/55 pb-1.5">
        <span className="text-[11.5px] font-semibold tracking-[-0.01em] text-foreground">
          {title}
        </span>
      </div>
      <div className="workbench-scroll flex min-h-0 flex-col gap-2 pb-0.5 text-[11.5px]">
        {children}
      </div>
    </section>
  );
}

/**
 * A titled section of the action record. The title and any pinned content stay put while the
 * body scrolls on its own; the record draws the separators between sections.
 */
export function RecordSection({
  title,
  pinned,
  children,
  ...props
}: Readonly<Omit<ComponentProps<"section">, "className" | "title" | "dangerouslySetInnerHTML">> & {
  readonly title: string;
  readonly pinned?: ReactNode;
}) {
  return (
    <section {...props} className="flex min-h-0 min-w-0 flex-col gap-2 pt-2.5">
      <h3 className="px-3.5 text-[10.5px] font-semibold tracking-wider text-muted-foreground uppercase">
        {title}
      </h3>
      {pinned !== undefined && <div className="px-3.5">{pinned}</div>}
      <div className="workbench-scroll min-h-0 flex-1 space-y-2 overflow-y-auto px-3.5 pb-3">
        {children}
      </div>
    </section>
  );
}

export function KeyValue({ rows }: { readonly rows: readonly (readonly [string, ReactNode])[] }) {
  return (
    <dl className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3 gap-y-1 text-[11px]">
      {rows.map(([key, value]) => (
        <div key={key} className="contents">
          <dt className="text-muted-foreground">{key}</dt>
          <dd className="m-0 min-w-0 tabular-nums text-foreground/95">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Hint({
  children,
  issue = false,
}: {
  readonly children: ReactNode;
  readonly issue?: boolean;
}) {
  return (
    <p
      className={cn(
        "m-0 text-[11px] leading-relaxed text-pretty",
        issue ? "text-warning-foreground" : "text-muted-foreground",
      )}
    >
      {children}
    </p>
  );
}

export function Prose({ children }: { readonly children: ReactNode }) {
  return <p className="m-0 leading-relaxed text-pretty text-foreground">{children}</p>;
}

export function Callout({
  tone,
  children,
}: {
  readonly tone: "ok" | "bad" | "warn";
  readonly children: ReactNode;
}) {
  return (
    <div
      className={cn(
        "rounded-lg border px-2.5 py-2 text-[11px] leading-relaxed",
        tone === "ok" && "border-success/25 bg-success/8",
        tone === "bad" && "border-destructive/30 bg-destructive/6",
        tone === "warn" && "border-warning/40 bg-warning/12 text-warning-foreground",
      )}
    >
      {children}
    </div>
  );
}

/** References navigate to the canonical entity inspector. */
export function OwnerLink({
  onClick,
  children,
}: {
  readonly onClick: () => void;
  readonly children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="cursor-pointer text-left font-medium text-pretty text-foreground underline decoration-border underline-offset-[3px] transition-colors hover:text-primary hover:decoration-foreground"
    >
      {children}
    </button>
  );
}
