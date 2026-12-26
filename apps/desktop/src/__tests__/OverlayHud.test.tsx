import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import type { ProposedAction } from "../types";

const invokeMock = vi.fn();

vi.mock("@tauri-apps/api/core", () => ({
  invoke: (...args: unknown[]) => invokeMock(...args),
}));

describe("OverlayHud", () => {
  beforeEach(() => {
    invokeMock.mockReset();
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
});
