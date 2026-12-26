import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type { ProposedAction, ServerMessage } from "../types";

const invokeMock = vi.fn();
const listenMock = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (...args: unknown[]) => invokeMock(...args),
}));

vi.mock("@tauri-apps/api/event", () => ({
  listen: (...args: unknown[]) => listenMock(...args),
}));

describe("OverlayHud", () => {
  beforeEach(() => {
    invokeMock.mockReset();
    listenMock.mockReset();
    listenMock.mockResolvedValue(() => {});
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "test-session-token",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: false,
        };
      }
      if (cmd === "set_click_through") {
        return true;
      }
      if (cmd === "abort_execution") {
        return true;
      }
      return null;
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("renders idle state without blocking pointer events", () => {
    render(<App />);

    const root = screen.getByTestId("overlay-root");
    expect(root).toHaveAttribute("data-mode", "idle");
    expect(root).toHaveAttribute("data-click-through", "true");
    expect(root).toHaveStyle({ pointerEvents: "none" });
    expect(screen.queryByTestId("command-pill")).not.toBeInTheDocument();
    expect(screen.queryByTestId("qa-popover")).not.toBeInTheDocument();
    expect(screen.queryByTestId("confirm-card")).not.toBeInTheDocument();
  });

  it("expands QaPopover with Copy button on ANSWER action", async () => {
    const user = userEvent.setup();
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });

    const answerAction: ProposedAction = {
      action_type: "ANSWER",
      text: "TypeError: Cannot read properties of undefined.\n\n```ts\nconst safe = obj?.value;\n```",
      confidence: 0.94,
      risk_level: "safe",
      reason: "Explained the error shown beneath the cursor",
    };

    render(<App initialState="answer" initialAction={answerAction} />);

    const popover = screen.getByTestId("qa-popover");
    expect(popover).toBeInTheDocument();
    expect(popover).toHaveTextContent("TypeError: Cannot read properties of undefined.");
    expect(popover).toHaveTextContent("const safe = obj?.value;");

    const copyButton = screen.getByRole("button", { name: /copy/i });
    await user.click(copyButton);

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(answerAction.text);
    });
    expect(screen.getByRole("button", { name: /copied/i })).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/follow-up/i)).toBeInTheDocument();
  });

  it("renders ConfirmCard on risky action and triggers abort on Escape", async () => {
    const user = userEvent.setup();
    const riskyAction: ProposedAction = {
      action_type: "CLICK",
      target: { x: 0.62, y: 0.78, monitor_id: "primary" },
      confidence: 0.88,
      risk_level: "risky",
      reason: "Clicking Delete permanently removes the selected file",
    };

    render(<App initialState="confirm" initialAction={riskyAction} />);

    const confirmCard = screen.getByTestId("confirm-card");
    expect(confirmCard).toBeInTheDocument();
    expect(confirmCard).toHaveTextContent(/Delete permanently/i);

    const reticle = screen.getByTestId("action-reticle");
    expect(reticle).toHaveStyle({ left: "62%", top: "78%" });

    await user.keyboard("{Escape}");

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("abort_execution");
    });
    expect(invokeMock).toHaveBeenCalledWith("set_click_through", { ignore: true });
    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-mode", "idle");
    expect(screen.queryByTestId("confirm-card")).not.toBeInTheDocument();
  });

  it("approves risky action on Enter inside ConfirmCard", async () => {
    const user = userEvent.setup();
    const onApprove = vi.fn();
    const riskyAction: ProposedAction = {
      action_type: "HOTKEY",
      keys: ["Ctrl", "Enter"],
      confidence: 0.91,
      risk_level: "risky",
      reason: "Submits the active message form",
    };

    render(
      <App
        initialState="confirm"
        initialAction={riskyAction}
        onApprove={onApprove}
      />
    );

    await user.keyboard("{Enter}");

    await waitFor(() => {
      expect(onApprove).toHaveBeenCalledWith([riskyAction]);
    });
    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-mode", "acting");
  });

  it("clamps ActionReticle normalized coordinates to [0, 1]", () => {
    const outOfBoundsAction: ProposedAction = {
      action_type: "CLICK",
      target: { x: 1.4, y: -0.2, monitor_id: "DP-1" },
      confidence: 0.75,
      risk_level: "safe",
      reason: "Click edge button",
    };

    render(<App initialState="acting" initialAction={outOfBoundsAction} />);

    const reticle = screen.getByTestId("action-reticle");
    expect(reticle).toHaveStyle({ left: "100%", top: "0%" });
    expect(reticle).toHaveAttribute("data-monitor-id", "DP-1");
  });

  it("renders SettingsModal tabs for BYOK, OpenClaw, exclusions, Python override, and training", async () => {
    const user = userEvent.setup();
    const onStartTraining = vi.fn();
    const onSaveSettings = vi.fn();

    render(
      <App
        initialState="command"
        initialSettingsOpen={true}
        onStartTraining={onStartTraining}
        onSaveSettings={onSaveSettings}
      />
    );

    expect(screen.getByTestId("settings-modal")).toBeInTheDocument();
    expect(screen.getByLabelText(/Gemini API Key/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Enable OpenClaw CLI bridge/i)).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: /Exclusions/i }));
    expect(screen.getByLabelText(/Excluded App Names/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Excluded Window Title/i)).toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: /Python \/ uv/i }));
    expect(screen.getByLabelText(/Custom Python Path/i)).toBeDisabled();
    await user.click(screen.getByLabelText(/Override with custom Python executable/i));
    expect(screen.getByLabelText(/Custom Python Path/i)).toBeEnabled();

    await user.click(screen.getByRole("tab", { name: /Local Training/i }));
    await user.click(screen.getByRole("button", { name: /Start Local Training/i }));
    expect(onStartTraining).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: /Save Settings/i }));
    expect(onSaveSettings).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("settings-modal")).not.toBeInTheDocument();
  });

  it("sends follow-up questions from QaPopover", async () => {
    const user = userEvent.setup();
    const onFollowUp = vi.fn();
    const answerAction: ProposedAction = {
      action_type: "ANSWER",
      text: "Check null guards before dereferencing.",
      confidence: 0.9,
      risk_level: "safe",
      reason: "Error explanation",
    };

    render(
      <App
        initialState="answer"
        initialAction={answerAction}
        onFollowUp={onFollowUp}
      />
    );

    await user.type(screen.getByPlaceholderText(/follow-up/i), "Show an example");
    await user.click(screen.getByRole("button", { name: /Send/i }));

    expect(onFollowUp).toHaveBeenCalledWith("Show an example", "gemini");
  });

  it("updates training status immediately and preserves it on Save Settings", async () => {
    const user = userEvent.setup();
    const onSaveSettings = vi.fn();

    render(
      <App initialState="command" initialSettingsOpen={true} onSaveSettings={onSaveSettings} />
    );

    await user.click(screen.getByRole("tab", { name: /Local Training/i }));
    expect(screen.getByTestId("training-status")).toHaveTextContent("idle");

    await user.click(screen.getByRole("button", { name: /Start Local Training/i }));
    expect(screen.getByTestId("training-status")).toHaveTextContent("training");
    expect(screen.getByRole("button", { name: /Training\.\.\./i })).toBeDisabled();

    await user.click(screen.getByRole("button", { name: /Save Settings/i }));
    expect(onSaveSettings).toHaveBeenCalledTimes(1);
    expect(onSaveSettings.mock.calls[0][0].training.status).toBe("training");

    await user.click(screen.getByRole("button", { name: /Open settings/i }));
    await user.click(screen.getByRole("tab", { name: /Local Training/i }));
    expect(screen.getByTestId("training-status")).toHaveTextContent("training");
  });

  it("does not stick busy when WS is disconnected and clears busy only on terminal messages", async () => {
    const user = userEvent.setup();

    // Part 1: disconnected WS does not leave busy stuck true.
    const { unmount } = render(<App initialState="command" />);
    const input = screen.getByPlaceholderText(/Ask about screen/i);
    await user.type(input, "Check layout");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));

    expect(screen.getByRole("button", { name: /^Run$/i })).toBeEnabled();
    expect(screen.getByText(/not connected/i)).toBeInTheDocument();
    unmount();

    // Part 2: connected WS keeps busy across pong/status and clears on error/answer/aborted.
    const sent: string[] = [];
    let latestWs: { onmessage: ((ev: { data: string }) => void) | null } | null = null;
    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      constructor(_url: string) {
        latestWs = this;
      }
      send(data: string) {
        sent.push(data);
      }
      close() {
        this.readyState = 3;
        this.onclose?.();
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "test-session-token",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: true,
        };
      }
      if (cmd === "get_active_window") {
        return {
          app_name: "Code",
          window_title: "main.py",
          process_id: 100,
          monitor_id: "primary",
        };
      }
      if (cmd === "capture_monitor") {
        return {
          monitor: { id: "primary", x: 0, y: 0, width: 1920, height: 1080, scale_factor: 1 },
          width: 1920,
          height: 1080,
          format: "png",
          data_b64: "cG5n",
        };
      }
      return true;
    });

    const emit = (msg: ServerMessage) => {
      act(() => {
        latestWs?.onmessage?.({ data: JSON.stringify(msg) });
      });
    };

    render(<App initialState="command" />);
    await waitFor(() => expect(latestWs).not.toBeNull());

    const submitAndAssertBusy = async (text: string) => {
      const box = screen.getByPlaceholderText(/Ask about screen/i);
      await user.clear(box);
      await user.type(box, text);
      await user.click(screen.getByRole("button", { name: /^Run$/i }));
      await waitFor(() =>
        expect(screen.getByRole("button", { name: /^\.\.\.$/i })).toBeDisabled()
      );
    };

    // Non-terminal messages ("pong", "status") must not clear busy.
    await submitAndAssertBusy("Run task");
    expect(sent.length).toBe(1);
    const payload = JSON.parse(sent[0]);
    expect(payload.app_name).toBe("Code");
    expect(payload.window_title).toBe("main.py");
    expect(payload.screenshot_b64).toBe("cG5n");
    // Context chips must be disabled while busy.
    expect(screen.getByRole("button", { name: "Explain this" })).toBeDisabled();
    emit({ type: "pong", actions: [], requires_confirmation: false, payload: {} });
    expect(screen.getByRole("button", { name: /^\.\.\.$/i })).toBeDisabled();
    emit({
      type: "status",
      actions: [],
      requires_confirmation: false,
      message: "buffered",
      payload: {},
    });
    expect(screen.getByRole("button", { name: /^\.\.\.$/i })).toBeDisabled();
    expect(screen.getByText("buffered")).toBeInTheDocument();

    // Terminal "error" clears busy.
    emit({
      type: "error",
      actions: [],
      requires_confirmation: false,
      message: "Provider timeout",
      payload: {},
    });
    expect(screen.getByRole("button", { name: /^Run$/i })).toBeEnabled();
    expect(screen.getByText("Provider timeout")).toBeInTheDocument();

    // Terminal "answer" clears busy and opens QaPopover.
    await submitAndAssertBusy("Explain error");
    emit({
      type: "answer",
      actions: [
        {
          action_type: "ANSWER",
          text: "Resolved explanation",
          confidence: 0.9,
          risk_level: "safe",
          reason: "Explained",
        },
      ],
      requires_confirmation: false,
      payload: {},
    });
    expect(screen.getByTestId("qa-popover")).toHaveTextContent("Resolved explanation");
  });

  it("fails closed on summon when get_active_window fails or returns empty metadata", async () => {
    const user = userEvent.setup();
    const sent: string[] = [];
    let latestWs: { onmessage: ((ev: { data: string }) => void) | null } | null = null;
    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(_url: string) {
        latestWs = this;
      }
      send(data: string) {
        sent.push(data);
      }
      close() {
        this.readyState = 3;
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);
    let winMode: "throw" | "empty" = "throw";
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "tok",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: true,
        };
      }
      if (cmd === "get_active_window") {
        if (winMode === "throw") {
          throw new Error("Wayland restricted");
        }
        return { app_name: "   ", window_title: "" };
      }
      return true;
    });

    render(<App initialState="command" />);
    await waitFor(() => expect(latestWs).not.toBeNull());

    const input = screen.getByPlaceholderText(/Ask about screen/i);
    await user.type(input, "Explain screen");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));

    await waitFor(() => {
      expect(screen.getByText(/unable to verify active window/i)).toBeInTheDocument();
    });
    expect(sent).toHaveLength(0);
    expect(screen.getByRole("button", { name: /^Run$/i })).toBeEnabled();

    winMode = "empty";
    await user.click(screen.getByRole("button", { name: /^Run$/i }));
    await waitFor(() => {
      expect(screen.getByText(/metadata is empty/i)).toBeInTheDocument();
    });
    expect(sent).toHaveLength(0);
    expect(screen.getByRole("button", { name: /^Run$/i })).toBeEnabled();
  });

  it("retries daemon WebSocket connection with backoff after cold-start errors", async () => {
    vi.useFakeTimers();
    const instances: Array<{
      onerror: (() => void) | null;
      onclose: (() => void) | null;
      onopen: (() => void) | null;
    }> = [];

    class MockWebSocket {
      static OPEN = 1;
      readyState = 0;
      onopen: (() => void) | null = null;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      constructor(_url: string) {
        instances.push(this);
      }
      send() {}
      close() {
        this.readyState = 3;
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "tok",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: true,
        };
      }
      return true;
    });

    const { unmount } = render(<App />);
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(instances).toHaveLength(1);

    // First disconnect schedules retry after 250ms.
    act(() => {
      instances[0].onerror?.();
      instances[0].onclose?.();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(249);
    });
    expect(instances).toHaveLength(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(instances).toHaveLength(2);

    // Second disconnect backs off to 500ms.
    act(() => {
      instances[1].onclose?.();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(499);
    });
    expect(instances).toHaveLength(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(instances).toHaveLength(3);

    // Unmount clears any pending timer so no extra attempt fires.
    act(() => {
      instances[2].onclose?.();
    });
    unmount();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(instances).toHaveLength(3);

    vi.useRealTimers();
  });

  it("supports openclaw provider selection in CommandPill", async () => {
    const user = userEvent.setup();
    const onSubmitPrompt = vi.fn();

    render(<App initialState="command" onSubmitPrompt={onSubmitPrompt} />);

    const select = screen.getByLabelText("AI provider");
    await user.selectOptions(select, "openclaw");
    expect(select).toHaveValue("openclaw");

    await user.type(screen.getByPlaceholderText(/Ask about screen/i), "Fix repo tests");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));
    expect(onSubmitPrompt).toHaveBeenCalledWith("Fix repo tests", "openclaw");
  });

  it("does not transition to acting on approve when WS is disconnected", async () => {
    const user = userEvent.setup();
    const riskyAction: ProposedAction = {
      action_type: "CLICK",
      target: { x: 0.5, y: 0.5, monitor_id: "primary" },
      confidence: 0.9,
      risk_level: "risky",
      reason: "Delete item",
    };

    render(<App initialState="confirm" initialAction={riskyAction} />);
    await user.keyboard("{Enter}");

    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-mode", "confirm");
    expect(screen.getByText(/not connected/i)).toBeInTheDocument();
  });

  it("closes SettingsModal on Escape without aborting and syncs click-through from idle", async () => {
    const user = userEvent.setup();

    render(<App initialState="idle" initialSettingsOpen={true} />);

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("set_click_through", { ignore: false });
    });
    expect(screen.getByTestId("settings-modal")).toBeInTheDocument();

    invokeMock.mockClear();
    await user.keyboard("{Escape}");

    await waitFor(() => {
      expect(screen.queryByTestId("settings-modal")).not.toBeInTheDocument();
    });
    expect(invokeMock).not.toHaveBeenCalledWith("abort_execution");
    expect(invokeMock).toHaveBeenCalledWith("set_click_through", { ignore: true });
  });

  it("drops stale summon when Escape is pressed while capture_monitor is in flight", async () => {
    const user = userEvent.setup();
    const sent: string[] = [];
    let latestWs: { onmessage: ((ev: { data: string }) => void) | null } | null = null;
    let resolveCapture: ((val: unknown) => void) | null = null;

    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(_url: string) {
        latestWs = this;
      }
      send(data: string) {
        sent.push(data);
      }
      close() {
        this.readyState = 3;
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "tok",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: true,
        };
      }
      if (cmd === "get_active_window") {
        return {
          app_name: "Code",
          window_title: "app.tsx",
          process_id: 1,
          monitor_id: "primary",
        };
      }
      if (cmd === "capture_monitor") {
        return new Promise((resolve) => {
          resolveCapture = resolve;
        });
      }
      return true;
    });

    render(<App initialState="command" />);
    await waitFor(() => expect(latestWs).not.toBeNull());

    const input = screen.getByPlaceholderText(/Ask about screen/i);
    await user.type(input, "Click save");
    await user.click(screen.getByRole("button", { name: /^Run$/i }));

    await waitFor(() => expect(resolveCapture).not.toBeNull());
    await user.keyboard("{Escape}");

    await act(async () => {
      resolveCapture?.({
        monitor: { id: "primary", x: 0, y: 0, width: 1920, height: 1080, scale_factor: 1 },
        width: 1920,
        height: 1080,
        format: "png",
        data_b64: "cG5n",
      });
      await Promise.resolve();
    });

    const parsed = sent.map((raw) => JSON.parse(raw) as { type: string });
    expect(parsed.some((m) => m.type === "summon")).toBe(false);
    expect(parsed.some((m) => m.type === "abort")).toBe(true);
    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-mode", "idle");
  });

  it("invokes inject_action for executable actions and skips DONE/ANSWER", async () => {
    let latestWs: { onmessage: ((ev: { data: string }) => void) | null } | null = null;

    class MockWebSocket {
      static OPEN = 1;
      readyState = 1;
      onmessage: ((ev: { data: string }) => void) | null = null;
      onclose: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(_url: string) {
        latestWs = this;
      }
      send() {}
      close() {
        this.readyState = 3;
      }
    }

    vi.stubGlobal("WebSocket", MockWebSocket);
    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "tok",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: true,
        };
      }
      return true;
    });

    render(<App initialState="command" />);
    await waitFor(() => expect(latestWs).not.toBeNull());

    const actionMsg: ServerMessage = {
      type: "action",
      request_id: "r1",
      actions: [
        {
          action_type: "CLICK",
          target: { x: 0.4, y: 0.6, monitor_id: "primary" },
          confidence: 0.95,
          risk_level: "safe",
          reason: "Focus search input",
        },
        {
          action_type: "TYPE",
          text: "hello",
          confidence: 0.9,
          risk_level: "safe",
          reason: "Type query",
        },
        {
          action_type: "ANSWER",
          text: "skip me",
          confidence: 1.0,
          risk_level: "safe",
          reason: "skip",
        },
        {
          action_type: "DONE",
          confidence: 1.0,
          risk_level: "safe",
          reason: "complete",
        },
      ],
      requires_confirmation: false,
      payload: {},
    };

    act(() => {
      latestWs?.onmessage?.({ data: JSON.stringify(actionMsg) });
    });

    await waitFor(() => {
      expect(invokeMock).toHaveBeenCalledWith("inject_action", {
        action: {
          action_type: "CLICK",
          target: { x: 0.4, y: 0.6, monitor_id: "primary" },
        },
      });
      expect(invokeMock).toHaveBeenCalledWith("inject_action", {
        action: {
          action_type: "TYPE",
          text: "hello",
        },
      });
    });

    const injectCalls = invokeMock.mock.calls.filter((c) => c[0] === "inject_action");
    expect(injectCalls).toHaveLength(2);
    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-mode", "acting");
  });

  it("opens command pill and updates cursor on magic-pointer://summon event", async () => {
    let handler: ((event: { payload: unknown }) => void) | null = null;
    listenMock.mockImplementation(async (eventName: string, cb: (event: { payload: unknown }) => void) => {
      if (eventName === "magic-pointer://summon") {
        handler = cb;
      }
      return () => {};
    });

    render(<App initialState="idle" />);
    await waitFor(() => expect(handler).not.toBeNull());

    act(() => {
      handler?.({
        payload: { cursor_x: 0.3, cursor_y: 0.7, monitor_id: "DP-2", source: "wiggle" },
      });
    });

    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-mode", "command");
    expect(screen.getByTestId("overlay-root")).toHaveAttribute("data-click-through", "false");
    expect(invokeMock).toHaveBeenCalledWith("set_click_through", { ignore: false });
  });

  it("syncs BYOK keys to POST /secrets and triggers POST /train with status update", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith("/secrets")) {
        return { ok: true, status: 200, json: async () => ({ provider: "gemini", configured: true }) };
      }
      if (url.endsWith("/train")) {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            status: "idle",
            epochs_completed: 10,
            last_loss: 0.1234,
            last_sample_count: 42,
            last_checkpoint: "/tmp/ckpt.pt",
          }),
        };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    });
    vi.stubGlobal("fetch", fetchMock);

    invokeMock.mockImplementation(async (cmd: string) => {
      if (cmd === "get_daemon_info") {
        return {
          host: "127.0.0.1",
          port: 49152,
          token: "bearer-tok-123",
          http_url: "http://127.0.0.1:49152",
          ws_url: "ws://127.0.0.1:49152/ws",
          running: true,
        };
      }
      return true;
    });

    render(<App initialState="command" initialSettingsOpen={true} />);

    await user.type(screen.getByLabelText(/Gemini API Key/i), "AIza-test-key");
    await user.click(screen.getByRole("button", { name: /Save Settings/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "http://127.0.0.1:49152/secrets",
        expect.objectContaining({
          method: "POST",
          headers: expect.objectContaining({
            Authorization: "Bearer bearer-tok-123",
            "Content-Type": "application/json",
          }),
          body: JSON.stringify({ provider: "gemini", api_key: "AIza-test-key" }),
        })
      );
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: /Open settings/i }));
    await user.click(screen.getByRole("tab", { name: /Local Training/i }));
    await user.click(screen.getByRole("button", { name: /Start Local Training/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "http://127.0.0.1:49152/train",
        expect.objectContaining({
          method: "POST",
          headers: expect.objectContaining({
            Authorization: "Bearer bearer-tok-123",
          }),
        })
      );
      expect(screen.getByTestId("training-status")).toHaveTextContent("ready");
    });
    expect(screen.getByText("0.1234")).toBeInTheDocument();
    expect(screen.getByText("42")).toBeInTheDocument();
  });
});
