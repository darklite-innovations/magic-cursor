import { useState, type FormEvent, type ReactNode } from "react";

export interface QaPopoverProps {
  text: string;
  reason?: string;
  confidence?: number;
  onFollowUp: (question: string) => void;
  onClose: () => void;
}

/** Renders simple inline `code` spans safely without dangerouslySetInnerHTML. */
function renderInlineCode(line: string, keyPrefix: string): ReactNode[] {
  const parts = line.split(/(`[^`]+`)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      return (
        <code key={`${keyPrefix}-code-${idx}`} className="mp-inline-code">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={`${keyPrefix}-txt-${idx}`}>{part}</span>;
  });
}

/** Lightweight markdown subset renderer for fenced code blocks, lists, headings, and paragraphs. */
function renderMarkdown(content: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const fenceRegex = /```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let blockIdx = 0;

  const pushTextBlocks = (chunk: string) => {
    const paragraphs = chunk.split(/\n{2,}/);
    for (const para of paragraphs) {
      const trimmed = para.trim();
      if (!trimmed) continue;
      const lines = trimmed.split("\n");
      if (lines.every((l) => /^[-*]\s+/.test(l.trim()))) {
        nodes.push(
          <ul key={`ul-${blockIdx++}`}>
            {lines.map((l, i) => (
              <li key={i}>
                {renderInlineCode(l.trim().replace(/^[-*]\s+/, ""), `li-${blockIdx}-${i}`)}
              </li>
            ))}
          </ul>
        );
      } else if (lines.length === 1 && /^#{1,4}\s+/.test(lines[0])) {
        nodes.push(
          <h4 key={`h-${blockIdx++}`}>
            {renderInlineCode(lines[0].replace(/^#{1,4}\s+/, ""), `h-${blockIdx}`)}
          </h4>
        );
      } else {
        nodes.push(
          <p key={`p-${blockIdx++}`}>
            {lines.map((line, i) => (
              <span key={i}>
                {renderInlineCode(line, `p-${blockIdx}-${i}`)}
                {i < lines.length - 1 ? <br /> : null}
              </span>
            ))}
          </p>
        );
      }
    }
  };

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      pushTextBlocks(content.slice(lastIndex, match.index));
    }
    const lang = match[1]?.trim();
    const code = match[2].replace(/\n$/, "");
    nodes.push(
      <pre key={`pre-${blockIdx++}`} className="mp-code-block">
        {lang ? <span className="mp-code-lang">{lang}</span> : null}
        <code>{code}</code>
      </pre>
    );
    lastIndex = fenceRegex.lastIndex;
  }

  if (lastIndex < content.length) {
    pushTextBlocks(content.slice(lastIndex));
  }

  return nodes;
}

export function QaPopover({
  text,
  reason,
  confidence,
  onFollowUp,
  onClose,
}: QaPopoverProps) {
  const [copied, setCopied] = useState(false);
  const [followUp, setFollowUp] = useState("");

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleFollowUpSubmit = (event: FormEvent) => {
    event.preventDefault();
    const trimmed = followUp.trim();
    if (!trimmed) return;
    onFollowUp(trimmed);
    setFollowUp("");
  };

  return (
    <section
      className="mp-glass mp-qa mp-interactive"
      data-testid="qa-popover"
      style={{ pointerEvents: "auto" }}
      aria-label="Magic Pointer Answer"
    >
      <div className="mp-qa-header">
        <span className="mp-qa-title">
          Answer
          {typeof confidence === "number"
            ? ` · ${Math.round(confidence * 100)}%`
            : ""}
        </span>
        <div className="mp-qa-actions">
          <button type="button" className="mp-btn mp-icon-btn" onClick={handleCopy}>
            {copied ? "Copied!" : "Copy"}
          </button>
          <button
            type="button"
            className="mp-btn mp-icon-btn"
            aria-label="Close answer popover"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>

      {reason ? <p className="mp-hint">{reason}</p> : null}

      <div className="mp-qa-body">{renderMarkdown(text)}</div>

      <form className="mp-qa-followup" onSubmit={handleFollowUpSubmit}>
        <input
          className="mp-qa-followup-input"
          type="text"
          value={followUp}
          placeholder="Ask a follow-up question..."
          onChange={(e) => setFollowUp(e.target.value)}
        />
        <button
          type="submit"
          className="mp-btn mp-btn-primary mp-icon-btn"
          disabled={!followUp.trim()}
        >
          Send
        </button>
      </form>
    </section>
  );
}
