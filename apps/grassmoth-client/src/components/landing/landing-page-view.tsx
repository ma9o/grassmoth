import { WorkspacesRail } from "./workspaces-rail";

export function LandingPageView({
  data,
  error,
  isLoading,
}: {
  readonly data: readonly string[] | undefined;
  readonly error: string | null;
  readonly isLoading: boolean;
}) {
  return (
    <div
      className="flex min-h-screen w-full flex-col justify-center bg-background px-4 py-12 sm:px-6"
      style={{
        backgroundImage: "radial-gradient(oklch(0.86 0.008 250) 0.85px, transparent 0.85px)",
        backgroundSize: "20px 20px",
      }}
    >
      <div className="mx-auto flex w-full max-w-xl flex-col gap-7 rounded-2xl border border-border/90 bg-card/95 p-8 shadow-[0_2px_10px_rgba(15,23,42,0.05)] backdrop-blur-xs">
        <header className="space-y-2.5">
          <div className="inline-flex items-center gap-2">
            <span aria-hidden="true" className="size-2.5 rounded-full bg-primary/85" />
            <h1 className="text-xl font-semibold tracking-tight text-foreground sm:text-2xl">
              grassmoth
            </h1>
          </div>
          <p className="text-[13px] leading-relaxed text-muted-foreground">
            Follow your studies, inspect models, and review results as your agent works.
          </p>
        </header>
        <section
          aria-labelledby="workspaces-heading"
          className="space-y-2.5 border-t border-border/70 pt-5"
        >
          <h2
            id="workspaces-heading"
            className="text-[11px] font-semibold tracking-wider text-muted-foreground uppercase"
          >
            Your studies
          </h2>
          <WorkspacesRail data={data} error={error} isLoading={isLoading} />
        </section>
      </div>
    </div>
  );
}
