import { type FormEvent } from "react";
import type { ProviderId } from "../types";

export interface CommandPillProps {
  prompt: string;
  provider: ProviderId;
  busy?: boolean;
  onPromptChange: (value: string) => void;
  onProviderChange: (provider: ProviderId) => void;
  onSubmit: (prompt: string) => void;
  onOpenSettings: () => void;
  onAbort: () => void;
}

const CONTEXT_CHIPS = [
  { label: "Explain this", prompt: "Explain what is under my cursor" },
  { label: "Fix error", prompt: "Explain and fix the error shown on screen" },
  { label: "Summarize", prompt: "Summarize the visible content" },
  { label: "Fill form", prompt: "Help fill out the active form carefully" },
];

export function CommandPill({
  prompt,
  provider,
  busy = false,
  onPromptChange,
  onProviderChange,
  onSubmit,
  onOpenSettings,
  onAbort,
}: CommandPillProps) {
  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = prompt.trim();
    if (trimmed && !busy) {
      onSubmit(trimmed);
    }
  };

  return (
    <form
      className="mp-glass mp-pill mp-interactive"
      data-testid="command-pill"
      style={{ pointerEvents: "auto" }}
      onSubmit={handleSubmit}
    >
      <div className="mp-pill-row">
        <span className="mp-orb" aria-hidden="true" />
        <input
          className="mp-input"
          type="text"
          value={prompt}
          autoFocus
          placeholder="Ask about screen or command Magic Pointer..."
          aria-label="Magic Pointer command prompt"
          onChange={(e) => onPromptChange(e.target.value)}
        />
        <select
          className="mp-select"
          aria-label="AI provider"
          value={provider}
          onChange={(e) => onProviderChange(e.target.value as ProviderId)}
        >
          <option value="gemini">Gemini</option>
          <option value="openai">OpenAI</option>
          <option value="claude">Claude</option>
          <option value="ollama">Ollama</option>
          <option value="custom">Custom</option>
          <option value="openclaw">OpenClaw</option>
        </select>
        <button
          type="submit"
          className="mp-btn mp-btn-primary mp-icon-btn"
          disabled={busy || !prompt.trim()}
        >
          {busy ? "..." : "Run"}
        </button>
        <button
          type="button"
          className="mp-btn mp-icon-btn"
          aria-label="Open settings"
          onClick={onOpenSettings}
        >
          Settings
        </button>
      </div>

      <div className="mp-chips">
        {CONTEXT_CHIPS.map((chip) => (
          <button
            key={chip.label}
            type="button"
            className="mp-chip"
            disabled={busy}
            onClick={() => {
              if (busy) return;
              onPromptChange(chip.prompt);
              onSubmit(chip.prompt);
            }}
          >
            {chip.label}
          </button>
        ))}
        <button
          type="button"
          className="mp-btn mp-btn-danger mp-icon-btn"
          style={{ marginLeft: "auto" }}
          onClick={onAbort}
        >
          Esc
        </button>
      </div>
    </form>
  );
}
