import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import "./styles.css";
import { ActionReticle } from "./components/ActionReticle";
import { CommandPill } from "./components/CommandPill";
import { ConfirmCard } from "./components/ConfirmCard";
import { QaPopover } from "./components/QaPopover";
import { SettingsModal } from "./components/SettingsModal";
import {
  DEFAULT_SETTINGS,
  SUMMON_EVENT_NAME,
  clampNormalized,
  type ActiveWindowInfo,
  type ClientMessage,
  type DaemonInfo,
  type DaemonTrainingStatusResponse,
  type HudMode,
  type InputActionPayload,
  type MonitorCaptureResult,
  type NormalizedPoint,
  type ProposedAction,
  type ProviderId,
  type ServerMessage,
  type SettingsState,
  type SummonEventPayload,
} from "./types";

export interface AppProps {
  initialState?: HudMode;
  initialAction?: ProposedAction | null;
  initialActions?: ProposedAction[];
  initialPrompt?: string;
  initialSettingsOpen?: boolean;
  initialCursor?: NormalizedPoint;
  onAbort?: () => void | Promise<void>;
  onApprove?: (actions: ProposedAction[]) => void | Promise<void>;
  onSubmitPrompt?: (prompt: string, provider: ProviderId) => void | Promise<void>;
  onFollowUp?: (followUp: string, provider: ProviderId) => void | Promise<void>;
  onSaveSettings?: (settings: SettingsState) => void;
  onStartTraining?: () => void | Promise<void>;
}

const DEFAULT_CURSOR: NormalizedPoint = { x: 0.5, y: 0.5, monitor_id: "primary" };
const WS_RETRY_INITIAL_MS = 250;
const WS_RETRY_MAX_MS = 5000;
const WS_MAX_RETRIES = 12;

type SummonContextResult =
  | {
      ok: true;
      app_name: string;
      window_title: string;
      screenshot_b64?: string;
    }
  | {
      ok: false;
      error: string;
    };

async function collectSummonContext(monitorId: string): Promise<SummonContextResult> {
  let activeWindow: ActiveWindowInfo | null | undefined;
  try {
    activeWindow = await invoke<ActiveWindowInfo>("get_active_window");
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    return {
      ok: false,
      error: `Blocked: unable to verify active window for privacy exclusions (${detail})`,
    };
  }

  const appName =
    activeWindow && typeof activeWindow === "object" && typeof activeWindow.app_name === "string"
      ? activeWindow.app_name.trim()
      : "";
  const windowTitle =
    activeWindow &&
    typeof activeWindow === "object" &&
    typeof activeWindow.window_title === "string"
      ? activeWindow.window_title.trim()
      : "";

  if (!appName && !windowTitle) {
    return {
      ok: false,
      error: "Blocked: active window metadata is empty; cannot verify privacy exclusions",
    };
  }

  let screenshotB64: string | undefined;
  try {
    const capture = await invoke<MonitorCaptureResult>("capture_monitor", {
      monitorId: activeWindow?.monitor_id || monitorId,
    });
    if (capture && typeof capture === "object" && typeof capture.data_b64 === "string" && capture.data_b64.length > 0) {
      screenshotB64 = capture.data_b64;
    }
  } catch {
    // Screen capture is optional when OS capture permissions are unavailable;
    // active window metadata has already been verified above.
  }

  return {
    ok: true,
    app_name: appName,
    window_title: windowTitle,
    screenshot_b64: screenshotB64,
  };
}

function buildInitialActions(
  initialAction?: ProposedAction | null,
  initialActions?: ProposedAction[]
): ProposedAction[] {
  if (initialActions && initialActions.length > 0) {
    return initialActions;
  }
  return initialAction ? [initialAction] : [];
}

function makeRequestId(): string {
  return `req-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
}

async function safeSetClickThrough(ignore: boolean): Promise<void> {
  try {
    await invoke<boolean>("set_click_through", { ignore });
  } catch {
    // Gracefully ignored when running outside a Tauri webview.
  }
}

async function safeAbortExecution(): Promise<void> {
  try {
    await invoke<boolean>("abort_execution");
  } catch {
    // Gracefully ignored when running outside a Tauri webview.
  }
}

function toInputAction(
  action: ProposedAction,
  fallbackCursor: NormalizedPoint
): InputActionPayload | null {
  switch (action.action_type) {
    case "MOVE":
      return action.target ? { action_type: "MOVE", target: action.target } : null;
    case "CLICK":
      return action.target ? { action_type: "CLICK", target: action.target } : null;
    case "DOUBLE_CLICK":
      return action.target ? { action_type: "DOUBLE_CLICK", target: action.target } : null;
    case "RIGHT_CLICK":
      return action.target ? { action_type: "RIGHT_CLICK", target: action.target } : null;
    case "DRAG":
      return action.target
        ? { action_type: "DRAG", from: fallbackCursor, to: action.target }
        : null;
    case "SCROLL": {
      const parsed = action.text ? Number.parseInt(action.text, 10) : Number.NaN;
      const deltaY = Number.isFinite(parsed)
        ? parsed
        : /\bup\b/i.test(action.reason)
          ? -3
          : 3;
      return {
        action_type: "SCROLL",
        target: action.target ?? null,
        delta_x: 0,
        delta_y: deltaY,
      };
    }
    case "TYPE":
      return typeof action.text === "string"
        ? { action_type: "TYPE", text: action.text }
        : null;
    case "HOTKEY":
      return Array.isArray(action.keys) && action.keys.length > 0
        ? { action_type: "HOTKEY", keys: action.keys }
        : null;
    case "ANSWER":
    case "DONE":
      return null;
  }
}

function mapTrainingStatus(
  raw: string | undefined,
  epochsCompleted: number
): SettingsState["training"]["status"] {
  if (raw === "training") return "training";
  if (raw === "error") return "error";
  if (raw === "ready" || epochsCompleted > 0) return "ready";
  return "idle";
}

export default function App({
  initialState = "idle",
  initialAction = null,
  initialActions,
  initialPrompt = "",
  initialSettingsOpen = false,
  initialCursor = DEFAULT_CURSOR,
  onAbort,
  onApprove,
  onSubmitPrompt,
  onFollowUp,
  onSaveSettings,
  onStartTraining,
}: AppProps) {
  const [mode, setMode] = useState<HudMode>(initialState);
  const [prompt, setPrompt] = useState(initialPrompt);
  const [actions, setActions] = useState<ProposedAction[]>(() =>
    buildInitialActions(initialAction, initialActions)
  );
  const [cursor, setCursor] = useState<NormalizedPoint>(initialCursor);
  const [settings, setSettings] = useState<SettingsState>(DEFAULT_SETTINGS);
  const [settingsOpen, setSettingsOpen] = useState(initialSettingsOpen);
  const [busy, setBusy] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const daemonInfoRef = useRef<DaemonInfo | null>(null);
  const requestIdRef = useRef<string | null>(null);
  const summonInFlightRef = useRef(false);
  const cursorRef = useRef(cursor);
  cursorRef.current = cursor;
  const trainingRef = useRef(settings.training);
  trainingRef.current = settings.training;

  const isIdle = mode === "idle" && !settingsOpen;
  const primaryAction = actions[0] ?? null;

  const sendWsMessage = useCallback((msg: ClientMessage): boolean => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(msg));
      return true;
    }
    return false;
  }, []);

  const handleServerMessage = useCallback((msg: ServerMessage) => {
    switch (msg.type) {
      case "confirm_request":
        setBusy(false);
        setErrorMessage(null);
        requestIdRef.current = msg.request_id ?? null;
        setActions(msg.actions);
        setMode("confirm");
        setStatusMessage("Confirmation required for risky action");
        void safeSetClickThrough(false);
        break;
      case "answer":
        setBusy(false);
        setErrorMessage(null);
        requestIdRef.current = msg.request_id ?? null;
        setActions(msg.actions);
        setMode("answer");
        setStatusMessage(null);
        void safeSetClickThrough(false);
        break;
      case "action": {
        setBusy(false);
        setErrorMessage(null);
        requestIdRef.current = msg.request_id ?? null;
        setActions(msg.actions);
        const executable = msg.actions.filter(
          (a) => a.action_type !== "ANSWER" && a.action_type !== "DONE"
        );
        if (executable.length === 0) {
          setMode("idle");
          setStatusMessage(null);
          void safeSetClickThrough(true);
        } else {
          setMode("acting");
          setStatusMessage(executable[0]?.reason ?? "Executing action...");
          const snapshotCursor = cursorRef.current;
          void (async () => {
            for (const act of executable) {
              const input = toInputAction(act, snapshotCursor);
              if (!input) {
                continue;
              }
              try {
                await invoke("inject_action", { action: input });
              } catch (err) {
                const detail = err instanceof Error ? err.message : String(err);
                setErrorMessage(`Action injection failed: ${detail}`);
                break;
              }
            }
          })();
        }
        break;
      }
      case "aborted":
        setBusy(false);
        setErrorMessage(null);
        setActions([]);
        setMode("idle");
        setStatusMessage(null);
        void safeSetClickThrough(true);
        break;
      case "error":
        setBusy(false);
        setErrorMessage(msg.message ?? "Daemon error");
        break;
      case "status":
        setStatusMessage(msg.message ?? null);
        break;
      case "pong":
        break;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    let retryAttempt = 0;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;

    const scheduleReconnect = () => {
      if (cancelled || retryTimer !== null || retryAttempt >= WS_MAX_RETRIES) {
        return;
      }
      const delay = Math.min(WS_RETRY_MAX_MS, WS_RETRY_INITIAL_MS * 2 ** retryAttempt);
      retryAttempt += 1;
      retryTimer = setTimeout(() => {
        retryTimer = null;
        void connectDaemon();
      }, delay);
    };

    const connectDaemon = async () => {
      try {
        const info = await invoke<DaemonInfo>("get_daemon_info");
        if (cancelled) {
          return;
        }
        if (!info || !info.running || !info.ws_url || !info.token) {
          daemonInfoRef.current = null;
          scheduleReconnect();
          return;
        }
        daemonInfoRef.current = info;
        const url = `${info.ws_url}?token=${encodeURIComponent(info.token)}`;
        const ws = new WebSocket(url);
        wsRef.current = ws;

        ws.onopen = () => {
          retryAttempt = 0;
        };
        ws.onmessage = (event) => {
          try {
            const parsed = JSON.parse(String(event.data)) as ServerMessage;
            handleServerMessage(parsed);
          } catch {
            setErrorMessage("Received malformed message from daemon");
          }
        };
        ws.onerror = () => {
          if (wsRef.current === ws) {
            wsRef.current = null;
          }
          if (!cancelled) {
            scheduleReconnect();
          }
        };
        ws.onclose = () => {
          if (wsRef.current === ws) {
            wsRef.current = null;
          }
          if (!cancelled) {
            scheduleReconnect();
          }
        };
      } catch {
        // Standalone / test environments may run without an active Tauri daemon.
        scheduleReconnect();
      }
    };

    void connectDaemon();

    return () => {
      cancelled = true;
      if (retryTimer !== null) {
        clearTimeout(retryTimer);
        retryTimer = null;
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [handleServerMessage]);

  useEffect(() => {
    if (initialSettingsOpen && initialState === "idle") {
      void safeSetClickThrough(false);
    }
  }, [initialSettingsOpen, initialState]);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | null = null;

    const setupListener = async () => {
      try {
        if (typeof listen !== "function") {
          return;
        }
        const stop = await listen<SummonEventPayload>(SUMMON_EVENT_NAME, (event) => {
          const payload = event?.payload;
          if (
            payload &&
            typeof payload.cursor_x === "number" &&
            typeof payload.cursor_y === "number"
          ) {
            setCursor({
              x: clampNormalized(payload.cursor_x),
              y: clampNormalized(payload.cursor_y),
              monitor_id: payload.monitor_id || "primary",
            });
          }
          setSettingsOpen(false);
          setErrorMessage(null);
          setMode("command");
          void safeSetClickThrough(false);
        });
        if (disposed) {
          stop();
        } else {
          unlisten = stop;
        }
      } catch {
        // Gracefully ignored when running outside a Tauri webview.
      }
    };

    void setupListener();
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const resolveDaemonInfo = useCallback(async (): Promise<DaemonInfo | null> => {
    const cached = daemonInfoRef.current;
    if (cached && cached.running && cached.http_url && cached.token) {
      return cached;
    }
    try {
      const info = await invoke<DaemonInfo>("get_daemon_info");
      if (info && info.running && info.http_url && info.token) {
        daemonInfoRef.current = info;
        return info;
      }
    } catch {
      // Standalone / test environments may run without an active Tauri daemon.
    }
    return null;
  }, []);

  const handleOpenSettings = useCallback(() => {
    setSettingsOpen(true);
    void safeSetClickThrough(false);
  }, []);

  const handleCloseSettings = useCallback(() => {
    setSettingsOpen(false);
    if (mode === "idle") {
      void safeSetClickThrough(true);
    }
  }, [mode]);

  const handleAbort = useCallback(async () => {
    const activeRequestId = requestIdRef.current;
    requestIdRef.current = null;
    summonInFlightRef.current = false;

    setBusy(false);
    setErrorMessage(null);
    setStatusMessage(null);
    setSettingsOpen(false);
    setActions([]);
    setMode("idle");

    sendWsMessage({ type: "abort", request_id: activeRequestId });
    await safeAbortExecution();
    await safeSetClickThrough(true);
    await onAbort?.();
  }, [onAbort, sendWsMessage]);

  const handleApprove = useCallback(async () => {
    const approved = actions;
    const sent = sendWsMessage({
      type: "confirm",
      request_id: requestIdRef.current,
      approved: true,
    });
    if (!sent && !onApprove) {
      setErrorMessage("Daemon WebSocket is not connected");
      return;
    }
    setMode("acting");
    setStatusMessage("Approved — executing action...");
    await onApprove?.(approved);
  }, [actions, onApprove, sendWsMessage]);

  const dispatchSummon = useCallback(
    async (
      text: string,
      options: { mode?: "auto" | "action" | "qa"; callback?: (p: string, prov: ProviderId) => void | Promise<void> }
    ) => {
      if (summonInFlightRef.current) {
        return;
      }
      setErrorMessage(null);
      const reqId = makeRequestId();
      requestIdRef.current = reqId;
      const wsOpen = wsRef.current?.readyState === WebSocket.OPEN;

      if (!wsOpen) {
        if (!options.callback) {
          setErrorMessage("Daemon WebSocket is not connected");
        }
        await options.callback?.(text, settings.defaultProvider);
        return;
      }

      summonInFlightRef.current = true;
      setBusy(true);
      let ctx: SummonContextResult;
      try {
        ctx = await collectSummonContext(cursor.monitor_id);
      } finally {
        if (requestIdRef.current === reqId) {
          summonInFlightRef.current = false;
        }
      }

      // Drop stale result if Escape/abort or a newer summon occurred during capture.
      if (requestIdRef.current !== reqId) {
        return;
      }

      if (!ctx.ok) {
        setBusy(false);
        setErrorMessage(ctx.error);
        return;
      }

      const msg: ClientMessage = {
        type: "summon",
        request_id: reqId,
        prompt: text,
        provider: settings.defaultProvider,
        app_name: ctx.app_name,
        window_title: ctx.window_title,
        cursor,
        ...(ctx.screenshot_b64 ? { screenshot_b64: ctx.screenshot_b64 } : {}),
        ...(options.mode ? { payload: { mode: options.mode } } : {}),
      };

      const sent = sendWsMessage(msg);
      if (sent) {
        setBusy(true);
      } else {
        setBusy(false);
        if (!options.callback) {
          setErrorMessage("Daemon WebSocket is not connected");
        }
      }
      await options.callback?.(text, settings.defaultProvider);
    },
    [cursor, sendWsMessage, settings.defaultProvider]
  );

  const handleSubmitPrompt = useCallback(
    async (text: string) => {
      await dispatchSummon(text, { callback: onSubmitPrompt });
    },
    [dispatchSummon, onSubmitPrompt]
  );

  const handleFollowUp = useCallback(
    async (question: string) => {
      await dispatchSummon(question, { mode: "qa", callback: onFollowUp });
    },
    [dispatchSummon, onFollowUp]
  );

  const applyDaemonTrainingStatus = useCallback((payload: DaemonTrainingStatusResponse) => {
    setSettings((prev) => {
      const epochsCompleted =
        typeof payload.epochs_completed === "number"
          ? payload.epochs_completed
          : prev.training.epoch;
      const nextTraining: SettingsState["training"] = {
        ...prev.training,
        status: mapTrainingStatus(payload.status, epochsCompleted),
        epoch: epochsCompleted,
        loss: payload.last_loss !== undefined ? payload.last_loss : prev.training.loss,
        samples:
          typeof payload.last_sample_count === "number"
            ? payload.last_sample_count
            : typeof payload.buffered_frames === "number"
              ? payload.buffered_frames
              : prev.training.samples,
        lastCheckpoint:
          payload.last_checkpoint !== undefined
            ? payload.last_checkpoint
            : prev.training.lastCheckpoint,
      };
      trainingRef.current = nextTraining;
      return { ...prev, training: nextTraining };
    });
  }, []);

  const handleSaveSettings = useCallback(
    (next: SettingsState) => {
      const merged: SettingsState = {
        ...next,
        training: trainingRef.current,
      };
      setSettings(merged);
      onSaveSettings?.(merged);

      const secretEntries: Array<[string, string]> = [
        ["gemini", next.byok.gemini],
        ["openai", next.byok.openai],
        ["claude", next.byok.claude],
        ["custom", next.byok.customApiKey],
      ].filter(([, val]) => val.trim().length > 0) as Array<[string, string]>;

      if (secretEntries.length === 0 || typeof fetch !== "function") {
        return;
      }

      void (async () => {
        const info = await resolveDaemonInfo();
        if (!info) {
          return;
        }
        for (const [provider, apiKey] of secretEntries) {
          try {
            const res = await fetch(`${info.http_url}/secrets`, {
              method: "POST",
              headers: {
                Authorization: `Bearer ${info.token}`,
                "Content-Type": "application/json",
              },
              body: JSON.stringify({ provider, api_key: apiKey.trim() }),
            });
            if (!res.ok) {
              setErrorMessage(`Failed to save ${provider} API key (HTTP ${res.status})`);
            }
          } catch {
            setErrorMessage(`Failed to sync ${provider} API key with local daemon`);
          }
        }
      })();
    },
    [onSaveSettings, resolveDaemonInfo]
  );

  const handleStartTraining = useCallback(async () => {
    setSettings((prev) => {
      const nextTraining = {
        ...prev.training,
        status: "training" as const,
      };
      trainingRef.current = nextTraining;
      return {
        ...prev,
        training: nextTraining,
      };
    });
    await onStartTraining?.();

    if (typeof fetch !== "function") {
      return;
    }
    const info = await resolveDaemonInfo();
    if (!info) {
      return;
    }

    try {
      const trainRes = await fetch(`${info.http_url}/train`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${info.token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ epochs: trainingRef.current.totalEpochs || 1 }),
      });
      if (trainRes.ok) {
        const payload = (await trainRes.json()) as DaemonTrainingStatusResponse;
        applyDaemonTrainingStatus(payload);
        return;
      }
      if (trainRes.status === 409) {
        const statusRes = await fetch(`${info.http_url}/training/status`, {
          headers: { Authorization: `Bearer ${info.token}` },
        });
        if (statusRes.ok) {
          const payload = (await statusRes.json()) as DaemonTrainingStatusResponse;
          applyDaemonTrainingStatus(payload);
        }
        return;
      }
      setSettings((prev) => {
        const nextTraining = { ...prev.training, status: "error" as const };
        trainingRef.current = nextTraining;
        return { ...prev, training: nextTraining };
      });
      setErrorMessage(`Local training request failed (HTTP ${trainRes.status})`);
    } catch {
      setSettings((prev) => {
        const nextTraining = { ...prev.training, status: "error" as const };
        trainingRef.current = nextTraining;
        return { ...prev, training: nextTraining };
      });
      setErrorMessage("Failed to reach local daemon training endpoint");
    }
  }, [applyDaemonTrainingStatus, onStartTraining, resolveDaemonInfo]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (settingsOpen) {
          event.preventDefault();
          const hasActiveExecution = mode === "acting" || mode === "confirm";
          handleCloseSettings();
          if (hasActiveExecution) {
            void handleAbort();
          }
          return;
        }
        if (!isIdle) {
          event.preventDefault();
          void handleAbort();
        }
        return;
      }

      if (event.key === "Enter" && mode === "confirm" && !settingsOpen) {
        const tag = (event.target as HTMLElement | null)?.tagName;
        if (tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "BUTTON") {
          event.preventDefault();
          void handleApprove();
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleAbort, handleApprove, handleCloseSettings, isIdle, mode, settingsOpen]);

  return (
    <div
      className="mp-overlay"
      data-testid="overlay-root"
      data-mode={mode}
      data-click-through={isIdle ? "true" : "false"}
      style={{ pointerEvents: "none" }}
    >
      {!isIdle && mode === "command" ? (
        <div
          className="mp-cursor-ring"
          style={{ left: `${cursor.x * 100}%`, top: `${cursor.y * 100}%` }}
          aria-hidden="true"
        />
      ) : null}

      {(mode === "acting" || mode === "confirm") && primaryAction ? (
        <ActionReticle action={primaryAction} />
      ) : null}

      {!isIdle ? (
        <div className="mp-hud-stack">
          {mode === "command" || mode === "acting" ? (
            <CommandPill
              prompt={prompt}
              provider={settings.defaultProvider}
              busy={busy}
              onPromptChange={setPrompt}
              onProviderChange={(defaultProvider) =>
                setSettings((prev) => ({ ...prev, defaultProvider }))
              }
              onSubmit={(text) => void handleSubmitPrompt(text)}
              onOpenSettings={handleOpenSettings}
              onAbort={() => void handleAbort()}
            />
          ) : null}

          {mode === "answer" && primaryAction ? (
            <QaPopover
              text={primaryAction.text ?? primaryAction.reason}
              reason={primaryAction.reason}
              confidence={primaryAction.confidence}
              onFollowUp={(q) => void handleFollowUp(q)}
              onClose={() => void handleAbort()}
            />
          ) : null}

          {mode === "confirm" ? (
            <ConfirmCard
              actions={actions}
              onApprove={() => void handleApprove()}
              onAbort={() => void handleAbort()}
            />
          ) : null}

          {statusMessage || errorMessage ? (
            <div className="mp-status">
              <span className={errorMessage ? "mp-status-error" : undefined}>
                {errorMessage ?? statusMessage}
              </span>
            </div>
          ) : null}
        </div>
      ) : null}

      {settingsOpen ? (
        <SettingsModal
          settings={settings}
          onSave={handleSaveSettings}
          onStartTraining={() => void handleStartTraining()}
          onClose={handleCloseSettings}
        />
      ) : null}
    </div>
  );
}
