import { useState } from "react";
import type { SettingsState } from "../types";

export interface SettingsModalProps {
  settings: SettingsState;
  onSave: (next: SettingsState) => void;
  onStartTraining: () => void;
  onClose: () => void;
}

type SettingsTab = "keys" | "exclusions" | "runtime" | "training";

export function SettingsModal({
  settings,
  onSave,
  onStartTraining,
  onClose,
}: SettingsModalProps) {
  const [tab, setTab] = useState<SettingsTab>("keys");
  const [draft, setDraft] = useState<Omit<SettingsState, "training">>(() => ({
    defaultProvider: settings.defaultProvider,
    byok: { ...settings.byok },
    openClawEnabled: settings.openClawEnabled,
    openClawPath: settings.openClawPath,
    exclusions: {
      app_names: [...settings.exclusions.app_names],
      title_patterns: [...settings.exclusions.title_patterns],
    },
    useCustomPython: settings.useCustomPython,
    customPythonPath: settings.customPythonPath,
  }));

  const [appNamesText, setAppNamesText] = useState(() =>
    settings.exclusions.app_names.join("\n")
  );
  const [titlePatternsText, setTitlePatternsText] = useState(() =>
    settings.exclusions.title_patterns.join("\n")
  );

  const handleSave = () => {
    const next: SettingsState = {
      ...draft,
      exclusions: {
        app_names: appNamesText
          .split("\n")
          .map((s) => s.trim())
          .filter(Boolean),
        title_patterns: titlePatternsText
          .split("\n")
          .map((s) => s.trim())
          .filter(Boolean),
      },
      // Preserve live training metrics/status rather than overwriting with stale modal state.
      training: settings.training,
    };
    onSave(next);
    onClose();
  };

  return (
    <div
      className="mp-modal-backdrop mp-interactive"
      data-testid="settings-modal"
      style={{ pointerEvents: "auto" }}
      role="dialog"
      aria-modal="true"
      aria-label="Magic Pointer Settings"
    >
      <div className="mp-glass mp-modal">
        <div className="mp-modal-header">
          <h2 className="mp-modal-title">Magic Pointer Settings</h2>
          <button
            type="button"
            className="mp-btn mp-icon-btn"
            aria-label="Close settings"
            onClick={onClose}
          >
            Close
          </button>
        </div>

        <div className="mp-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "keys"}
            className={`mp-tab${tab === "keys" ? " mp-tab--active" : ""}`}
            onClick={() => setTab("keys")}
          >
            BYOK &amp; OpenClaw
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "exclusions"}
            className={`mp-tab${tab === "exclusions" ? " mp-tab--active" : ""}`}
            onClick={() => setTab("exclusions")}
          >
            Exclusions
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "runtime"}
            className={`mp-tab${tab === "runtime" ? " mp-tab--active" : ""}`}
            onClick={() => setTab("runtime")}
          >
            Python / uv
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "training"}
            className={`mp-tab${tab === "training" ? " mp-tab--active" : ""}`}
            onClick={() => setTab("training")}
          >
            Local Training
          </button>
        </div>

        <div className="mp-modal-body">
          {tab === "keys" ? (
            <>
              <p className="mp-hint">
                Keys are held in memory for OS-keychain vault sync and are never logged or committed.
              </p>
              <div className="mp-field">
                <label htmlFor="mp-key-gemini">Gemini API Key</label>
                <input
                  id="mp-key-gemini"
                  type="password"
                  autoComplete="off"
                  value={draft.byok.gemini}
                  onChange={(e) =>
                    setDraft({ ...draft, byok: { ...draft.byok, gemini: e.target.value } })
                  }
                  placeholder="Stored in OS keychain"
                />
              </div>
              <div className="mp-field">
                <label htmlFor="mp-key-openai">OpenAI API Key</label>
                <input
                  id="mp-key-openai"
                  type="password"
                  autoComplete="off"
                  value={draft.byok.openai}
                  onChange={(e) =>
                    setDraft({ ...draft, byok: { ...draft.byok, openai: e.target.value } })
                  }
                  placeholder="Stored in OS keychain"
                />
              </div>
              <div className="mp-field">
                <label htmlFor="mp-key-claude">Anthropic (Claude) API Key</label>
                <input
                  id="mp-key-claude"
                  type="password"
                  autoComplete="off"
                  value={draft.byok.claude}
                  onChange={(e) =>
                    setDraft({ ...draft, byok: { ...draft.byok, claude: e.target.value } })
                  }
                  placeholder="Stored in OS keychain"
                />
              </div>
              <div className="mp-field">
                <label htmlFor="mp-custom-url">Custom / Ollama OpenAI-Compatible Base URL</label>
                <input
                  id="mp-custom-url"
                  type="text"
                  value={draft.byok.customBaseUrl}
                  onChange={(e) =>
                    setDraft({ ...draft, byok: { ...draft.byok, customBaseUrl: e.target.value } })
                  }
                  placeholder={draft.byok.ollamaBaseUrl}
                />
              </div>
              <div className="mp-field">
                <label htmlFor="mp-key-custom">Custom Endpoint API Key (optional)</label>
                <input
                  id="mp-key-custom"
                  type="password"
                  autoComplete="off"
                  value={draft.byok.customApiKey}
                  onChange={(e) =>
                    setDraft({ ...draft, byok: { ...draft.byok, customApiKey: e.target.value } })
                  }
                />
              </div>
              <div className="mp-toggle-row">
                <span>Enable OpenClaw CLI bridge</span>
                <input
                  type="checkbox"
                  aria-label="Enable OpenClaw CLI bridge"
                  checked={draft.openClawEnabled}
                  onChange={(e) =>
                    setDraft({ ...draft, openClawEnabled: e.target.checked })
                  }
                />
              </div>
              {draft.openClawEnabled ? (
                <div className="mp-field">
                  <label htmlFor="mp-openclaw-path">OpenClaw CLI binary</label>
                  <input
                    id="mp-openclaw-path"
                    type="text"
                    value={draft.openClawPath}
                    onChange={(e) =>
                      setDraft({ ...draft, openClawPath: e.target.value })
                    }
                  />
                </div>
              ) : null}
            </>
          ) : null}

          {tab === "exclusions" ? (
            <>
              <p className="mp-hint">
                Rolling-buffer capture and AI routing automatically pause for matching apps or window titles.
              </p>
              <div className="mp-field">
                <label htmlFor="mp-excluded-apps">Excluded App Names (one per line)</label>
                <textarea
                  id="mp-excluded-apps"
                  value={appNamesText}
                  onChange={(e) => setAppNamesText(e.target.value)}
                />
              </div>
              <div className="mp-field">
                <label htmlFor="mp-excluded-titles">Excluded Window Title Regex Patterns (one per line)</label>
                <textarea
                  id="mp-excluded-titles"
                  value={titlePatternsText}
                  onChange={(e) => setTitlePatternsText(e.target.value)}
                />
              </div>
            </>
          ) : null}

          {tab === "runtime" ? (
            <>
              <p className="mp-hint">
                Magic Pointer defaults to an auto-managed <code>uv</code> virtual environment with CUDA/MPS/CPU detection.
              </p>
              <div className="mp-toggle-row">
                <span>Override with custom Python executable</span>
                <input
                  type="checkbox"
                  aria-label="Override with custom Python executable"
                  checked={draft.useCustomPython}
                  onChange={(e) =>
                    setDraft({ ...draft, useCustomPython: e.target.checked })
                  }
                />
              </div>
              <div className="mp-field">
                <label htmlFor="mp-python-path">Custom Python Path</label>
                <input
                  id="mp-python-path"
                  type="text"
                  disabled={!draft.useCustomPython}
                  value={draft.customPythonPath}
                  onChange={(e) =>
                    setDraft({ ...draft, customPythonPath: e.target.value })
                  }
                  placeholder="/path/to/venv/bin/python3"
                />
              </div>
            </>
          ) : null}

          {tab === "training" ? (
            <>
              <p className="mp-hint">
                Train your lightweight from-scratch PyTorch Hybrid Grounder locally from rolling-buffer demos and BYOK teacher runs.
              </p>
              <div className="mp-metrics-grid">
                <div className="mp-metric-card">
                  <div className="mp-metric-label">Status</div>
                  <div className="mp-metric-value" data-testid="training-status">
                    {settings.training.status}
                  </div>
                </div>
                <div className="mp-metric-card">
                  <div className="mp-metric-label">Device</div>
                  <div className="mp-metric-value">{settings.training.device}</div>
                </div>
                <div className="mp-metric-card">
                  <div className="mp-metric-label">Epoch</div>
                  <div className="mp-metric-value">
                    {settings.training.epoch} / {settings.training.totalEpochs}
                  </div>
                </div>
                <div className="mp-metric-card">
                  <div className="mp-metric-label">Samples</div>
                  <div className="mp-metric-value">{settings.training.samples}</div>
                </div>
                <div className="mp-metric-card">
                  <div className="mp-metric-label">Loss</div>
                  <div className="mp-metric-value">
                    {settings.training.loss !== null ? settings.training.loss.toFixed(4) : "—"}
                  </div>
                </div>
                <div className="mp-metric-card">
                  <div className="mp-metric-label">Accuracy</div>
                  <div className="mp-metric-value">
                    {settings.training.accuracy !== null
                      ? `${(settings.training.accuracy * 100).toFixed(1)}%`
                      : "—"}
                  </div>
                </div>
              </div>
              <div className="mp-confirm-buttons">
                <button
                  type="button"
                  className="mp-btn mp-btn-primary"
                  onClick={onStartTraining}
                  disabled={settings.training.status === "training"}
                >
                  {settings.training.status === "training"
                    ? "Training..."
                    : "Start Local Training"}
                </button>
              </div>
            </>
          ) : null}
        </div>

        <div className="mp-modal-footer">
          <button type="button" className="mp-btn" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="mp-btn mp-btn-primary" onClick={handleSave}>
            Save Settings
          </button>
        </div>
      </div>
    </div>
  );
}
