/** Shared TypeScript types aligned with daemon protocol.py, exclusions.py, and Tauri lib.rs. */

export interface NormalizedPoint {
  x: number;
  y: number;
  monitor_id: string;
}

export type ActionType =
  | "MOVE"
  | "CLICK"
  | "DOUBLE_CLICK"
  | "RIGHT_CLICK"
  | "DRAG"
  | "SCROLL"
  | "TYPE"
  | "HOTKEY"
  | "ANSWER"
  | "DONE";

export type RiskLevel = "safe" | "risky";

export interface ProposedAction {
  action_type: ActionType;
  target?: NormalizedPoint | null;
  text?: string | null;
  keys?: string[] | null;
  confidence: number;
  risk_level: RiskLevel;
  reason: string;
}

export type ClientMessageType =
  | "summon"
  | "abort"
  | "confirm"
  | "buffer_frame"
  | "ping";

export interface ClientMessage {
  type: ClientMessageType;
  request_id?: string | null;
  prompt?: string | null;
  provider?: string | null;
  app_name?: string | null;
  window_title?: string | null;
  cursor?: NormalizedPoint | null;
  screenshot_b64?: string | null;
  approved?: boolean | null;
  payload?: Record<string, unknown>;
}

export type ServerMessageType =
  | "action"
  | "answer"
  | "confirm_request"
  | "status"
  | "error"
  | "aborted"
  | "pong";

export interface ServerMessage {
  type: ServerMessageType;
  request_id?: string | null;
  actions: ProposedAction[];
  requires_confirmation: boolean;
  message?: string | null;
  payload: Record<string, unknown>;
}

export interface DaemonInfo {
  host: string;
  port: number;
  token: string;
  http_url: string;
  ws_url: string;
  running: boolean;
}

export interface OverlayPosition {
  x: number;
  y: number;
  mode: string;
}

export interface SummonOverlayResult {
  position: OverlayPosition;
  click_through: boolean;
  placement_restricted: boolean;
}

export interface ExclusionRules {
  app_names: string[];
  title_patterns: string[];
}

export type ProviderId =
  | "gemini"
  | "openai"
  | "claude"
  | "custom"
  | "ollama"
  | "openclaw";

export interface ActiveWindowInfo {
  app_name: string;
  window_title: string;
  process_id?: number | null;
  monitor_id?: string | null;
}

export interface MonitorBounds {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  scale_factor: number;
}

export interface MonitorCaptureResult {
  monitor: MonitorBounds;
  width: number;
  height: number;
  format: string;
  data_b64: string;
}

export const SUMMON_EVENT_NAME = "magic-pointer://summon";

export interface SummonEventPayload {
  cursor_x: number;
  cursor_y: number;
  monitor_id: string;
  source: string;
}

export type InputActionPayload =
  | { action_type: "MOVE"; target: NormalizedPoint }
  | { action_type: "CLICK"; target: NormalizedPoint }
  | { action_type: "DOUBLE_CLICK"; target: NormalizedPoint }
  | { action_type: "RIGHT_CLICK"; target: NormalizedPoint }
  | { action_type: "DRAG"; from: NormalizedPoint; to: NormalizedPoint }
  | {
      action_type: "SCROLL";
      target: NormalizedPoint | null;
      delta_x: number;
      delta_y: number;
    }
  | { action_type: "TYPE"; text: string }
  | { action_type: "HOTKEY"; keys: string[] };

export interface DaemonTrainingStatusResponse {
  status: string;
  epochs_completed?: number;
  last_loss?: number | null;
  last_sample_count?: number;
  last_checkpoint?: string | null;
  last_error?: string | null;
  buffered_frames?: number;
}

export interface SecretStatusResponse {
  [provider: string]: { configured: boolean };
}

export type HudMode = "idle" | "command" | "answer" | "acting" | "confirm";

export interface ByokKeys {
  gemini: string;
  openai: string;
  claude: string;
  customApiKey: string;
  customBaseUrl: string;
  ollamaBaseUrl: string;
}

export interface TrainingMetrics {
  status: "idle" | "training" | "ready" | "error";
  device: string;
  epoch: number;
  totalEpochs: number;
  loss: number | null;
  accuracy: number | null;
  samples: number;
  lastCheckpoint: string | null;
}

export interface SettingsState {
  defaultProvider: ProviderId;
  byok: ByokKeys;
  openClawEnabled: boolean;
  openClawPath: string;
  exclusions: ExclusionRules;
  useCustomPython: boolean;
  customPythonPath: string;
  training: TrainingMetrics;
}

export const DEFAULT_EXCLUSION_RULES: ExclusionRules = {
  app_names: [
    "1Password",
    "Bitwarden",
    "KeePass",
    "KeePassXC",
    "LastPass",
    "Dashlane",
    "Proton Pass",
    "Enpass",
    "RoboForm",
    "Apple Passwords",
  ],
  title_patterns: [
    "(?i)\\bincognito\\b",
    "(?i)\\bprivate browsing\\b",
    "(?i)\\binprivate\\b",
    "(?i)\\bguest\\b.*\\bwindow\\b",
    "(?i)\\b(bank|banking|credit union)\\b",
    "(?i)\\b(password|passkey|vault|2fa|authenticator)\\b",
  ],
};

export const DEFAULT_SETTINGS: SettingsState = {
  defaultProvider: "gemini",
  byok: {
    gemini: "",
    openai: "",
    claude: "",
    customApiKey: "",
    customBaseUrl: "",
    ollamaBaseUrl: "http://127.0.0.1:11434/v1",
  },
  openClawEnabled: false,
  openClawPath: "openclaw",
  exclusions: {
    app_names: [...DEFAULT_EXCLUSION_RULES.app_names],
    title_patterns: [...DEFAULT_EXCLUSION_RULES.title_patterns],
  },
  useCustomPython: false,
  customPythonPath: "",
  training: {
    status: "idle",
    device: "auto (CUDA / MPS / CPU)",
    epoch: 0,
    totalEpochs: 10,
    loss: null,
    accuracy: null,
    samples: 0,
    lastCheckpoint: null,
  },
};

/** Clamps a normalized screen coordinate cleanly into [0, 1]. */
export function clampNormalized(value: number): number {
  if (!Number.isFinite(value)) return 0.5;
  return Math.max(0, Math.min(1, value));
}
