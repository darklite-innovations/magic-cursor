import { clampNormalized, type ProposedAction } from "../types";

export interface ConfirmCardProps {
  actions: ProposedAction[];
  onApprove: () => void;
  onAbort: () => void;
}

export function ConfirmCard({ actions, onApprove, onAbort }: ConfirmCardProps) {
  const primary = actions[0];
  if (!primary) {
    return null;
  }

  const detailParts: string[] = [];
  if (primary.target) {
    detailParts.push(
      `target (${clampNormalized(primary.target.x).toFixed(2)}, ${clampNormalized(primary.target.y).toFixed(2)}) [${primary.target.monitor_id}]`
    );
  }
  if (primary.text) {
    detailParts.push(`text: "${primary.text}"`);
  }
  if (primary.keys && primary.keys.length > 0) {
    detailParts.push(`keys: ${primary.keys.join("+")}`);
  }

  return (
    <section
      className="mp-glass mp-confirm mp-interactive"
      data-testid="confirm-card"
      style={{ pointerEvents: "auto" }}
      role="alertdialog"
      aria-label="Confirm risky action"
    >
      <div className="mp-confirm-header">
        <span className="mp-badge mp-badge-risky">Risky Action</span>
        <span className="mp-hint">
          {primary.action_type} · {Math.round(clampNormalized(primary.confidence) * 100)}%
          {actions.length > 1 ? ` (+${actions.length - 1} more)` : ""}
        </span>
      </div>

      <p className="mp-confirm-reason">{primary.reason}</p>

      {detailParts.length > 0 ? (
        <div className="mp-confirm-meta">{detailParts.join(" · ")}</div>
      ) : null}

      <div className="mp-confirm-buttons">
        <button
          type="button"
          className="mp-btn mp-btn-danger"
          onClick={onAbort}
        >
          Abort <span className="mp-kbd">Esc</span>
        </button>
        <button
          type="button"
          className="mp-btn mp-btn-primary"
          onClick={onApprove}
        >
          Approve <span className="mp-kbd">Enter</span>
        </button>
      </div>
    </section>
  );
}
