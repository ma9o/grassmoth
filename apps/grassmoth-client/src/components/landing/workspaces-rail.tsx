"use client";

import Link from "next/link";
import { Skeleton } from "@/components/ui/skeleton";

export function WorkspacesRail({
  data: workspaces = [],
  error,
  isLoading,
}: {
  readonly data: readonly string[] | undefined;
  readonly error: string | null;
  readonly isLoading: boolean;
}) {
  return (
    <div className="w-full max-w-2xl mx-auto space-y-3">
      {isLoading && (
        <>
          <SkeletonCard />
          <SkeletonCard />
          <SkeletonCard />
        </>
      )}

      {!isLoading && error && (
        <p className="text-sm text-muted-foreground text-center py-8">{error}</p>
      )}

      {!isLoading && !error && workspaces.length === 0 && (
        <p className="text-sm text-muted-foreground text-center py-8">
          No studies yet. Studies created by your agent will appear here.
        </p>
      )}

      {!isLoading &&
        !error &&
        workspaces.map((workspaceId) => (
          <Link
            key={workspaceId}
            href={`/workspaces/${workspaceId}`}
            className="group flex items-center gap-3 rounded-xl border border-border/90 bg-surface-subtle/50 px-4 py-3 font-mono text-[13px] font-semibold text-foreground shadow-[0_1px_1.5px_rgba(15,23,42,0.03)] transition-all hover:border-slate-400 hover:bg-card hover:shadow-[0_2px_6px_rgba(15,23,42,0.06)] focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none after:ml-auto after:font-sans after:text-sm after:font-normal after:text-muted-foreground after:transition-transform after:content-['→'] hover:after:translate-x-0.5 hover:after:text-foreground"
          >
            <span
              aria-hidden="true"
              className="size-1.5 flex-none rounded-full bg-slate-400 transition-colors group-hover:bg-primary"
            />
            {workspaceId}
          </Link>
        ))}
    </div>
  );
}

function SkeletonCard() {
  return (
    <div className="rounded-lg border bg-card px-4 py-3 shadow-sm">
      <Skeleton className="h-5 w-32" />
    </div>
  );
}
