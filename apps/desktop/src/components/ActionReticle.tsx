import { clampNormalized, type ProposedAction } from "../types";

export interface ActionReticleProps {
  action: ProposedAction;
}

export function ActionReticle({ action }: ActionReticleProps) {
  if (!action.target) {
    return null;
  }

  const leftPct = `${clampNormalized(action.target.x) * 100}%`;
  const topPct = `${clampNormalized(action.target.y) * 100}%`;
  const isRisky = action.risk_level === "risky";

  return (
    <div
      className={`mp-reticle${isRisky ? " mp-reticle--risky" : ""}`}
      data-testid="action-reticle"
      data-monitor-id={action.target.monitor_id}
      style={{ left: leftPct, top: topPct }}
      aria-hidden="true"
    >
      <div className="mp-reticle-ring">
        <span className="mp-reticle-dot" />
      </div>
      <div className="mp-reticle-label">
        {action.action_type} · {Math.round(clampNormalized(action.confidence) * 100)}%
      </div>
    </div>
  );
}
