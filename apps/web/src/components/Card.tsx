import type { ReactNode } from "react";

interface CardProps {
  title?: ReactNode;
  icon?: ReactNode;
  kicker?: ReactNode;
  action?: ReactNode;
  className?: string;
  bodyClassName?: string;
  children: ReactNode;
}

/** Standard elevated panel with an optional titled header. */
export function Card({
  title,
  icon,
  kicker,
  action,
  className = "",
  bodyClassName = "card-body",
  children,
}: CardProps) {
  return (
    <section className={`card ${className}`}>
      {(title || action) && (
        <header className="card-head">
          <div className="card-title">
            {icon && <span className="ic">{icon}</span>}
            <span>{title}</span>
            {kicker && <span className="card-kicker">{kicker}</span>}
          </div>
          {action}
        </header>
      )}
      <div className={bodyClassName}>{children}</div>
    </section>
  );
}

interface MetricProps {
  label: string;
  value: ReactNode;
  unit?: string;
  tone?: "good" | "warn" | "bad";
}

export function Metric({ label, value, unit, tone }: MetricProps) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <span className={`metric-value ${tone ?? ""}`}>
        {value}
        {unit && <small>{unit}</small>}
      </span>
    </div>
  );
}
