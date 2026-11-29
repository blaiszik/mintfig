import React, { useLayoutEffect, useRef, useState } from "react";
import {
  AbsoluteFill,
  Composition,
  Easing,
  Img,
  interpolate,
  staticFile,
  useCurrentFrame,
} from "remotion";
import agentAssets from "./agent_assets.json";
import checkAssets from "./assets.json";

// README GIF compositions (1280x720 @ 15 fps), encoded by make_readme_gifs.py.
// A README shows them about 850 px wide (0.66x), so body text is >= 20 px and key lines
// >= 26 px, and content fills the frame. Flat colours only: no gradients or blurred
// shadows, which band in a 256-colour GIF.
// Everything inside the chat window, terminal and figures is real tool output, written by
// make_agent_assets.py (src/agent_assets.json) and make_assets.py (src/assets.json).

export const README_W = 1280;
export const README_H = 720;
export const README_FPS = 15;
export const OPENER_DURATION = 314; // 20.9 s; the last frame is frame 0, so the loop is seamless
export const CHECK_DURATION = 300; // 20.0 s

const C = {
  bg: "#0B1020",
  panel: "#11192E",
  term: "#0D1426",
  termBar: "#131D35",
  line: "#263659",
  ink: "#F1F5FC",
  muted: "#A7B3CC",
  mint: "#34D8A0",
  mintDark: "#149E70",
  blue: "#7FB2FF",
  amber: "#F6B941",
  red: "#FF5D6C",
  page: "#FFFFFF",
  pageInk: "#1A1D21",
  pageMuted: "#5B6570",
  pageLine: "#E2E7EE",
  bubble: "#EEF1F5",
};

const SANS = '-apple-system, "SF Pro Display", "Helvetica Neue", Helvetica, Arial, sans-serif';
const UI = 'system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif';
const MONO = '"SF Mono", Menlo, "JetBrains Mono", Consolas, monospace';

const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const ease = Easing.bezier(0.33, 0, 0.2, 1);
const ramp = (f: number, a: number, b: number) =>
  interpolate(f, [a, b], [0, 1], { ...clamp, easing: ease });
const within = (f: number, [a, b]: readonly [number, number]) => f >= a && f < b;

const Html: React.FC<{ html: string; style?: React.CSSProperties; className?: string }> = React.memo(
  ({ html, style, className }) => (
    <div className={className} style={style} dangerouslySetInnerHTML={{ __html: html }} />
  ),
);

// ============================================================================
// Shared caption band: eyebrow + title + one line of body, progress pills right.
// ============================================================================

type Caption = {
  at: readonly [number, number];
  eyebrow: string;
  accent: string;
  title: string;
  body: string;
  pill: string;
};

const BAND_H = 94;

const CaptionBand: React.FC<{
  captions: Caption[];
  active: number;
  opacity: number;
  brand: string;
}> = ({ captions, active, opacity, brand }) => {
  const cap = captions[active];
  return (
    <div
      style={{
        position: "absolute",
        left: 28,
        right: 28,
        top: 0,
        height: BAND_H,
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        fontFamily: SANS,
      }}
    >
      <div style={{ opacity, transform: `translateY(${(1 - opacity) * 6}px)` }}>
        <div style={{ display: "flex", alignItems: "center", gap: 14 }}>
          <span
            style={{
              padding: "4px 11px",
              borderRadius: 999,
              border: `1.5px solid ${cap.accent}`,
              color: cap.accent,
              fontFamily: MONO,
              fontSize: 16,
              fontWeight: 700,
              letterSpacing: 0.8,
              textTransform: "uppercase",
              whiteSpace: "nowrap",
            }}
          >
            {cap.eyebrow}
          </span>
          <span style={{ color: C.ink, fontSize: 33, fontWeight: 780, letterSpacing: -0.6 }}>
            {cap.title}
          </span>
        </div>
        <div style={{ color: C.muted, fontSize: 21, marginTop: 8 }}>{cap.body}</div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 10 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ width: 11, height: 11, borderRadius: 3, background: C.mint }} />
          <span style={{ fontFamily: MONO, fontSize: 17, fontWeight: 700, color: C.ink }}>{brand}</span>
        </div>
        <div style={{ display: "flex", gap: 6 }}>
          {captions.map((c, i) => {
            const cur = i === active;
            return (
              <span
                key={c.pill}
                style={{
                  padding: "3px 9px",
                  borderRadius: 7,
                  border: `1.5px solid ${cur ? c.accent : C.line}`,
                  background: cur ? "#15233D" : C.bg,
                  color: cur ? c.accent : i < active ? "#8FB5AA" : "#7A87A3",
                  fontFamily: MONO,
                  fontSize: 15,
                  fontWeight: cur ? 700 : 500,
                }}
              >
                {c.pill}
              </span>
            );
          })}
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// 1. README OPENER: wall of numbers -> mintchip chips -> mintchip table ->
//    mintfig figure (hover + cite) -> the same spec as `mintfig show --matrix`
// ============================================================================

const OS = {
  wall: [0, 42],
  chips: [42, 102],
  table: [102, 144],
  figure: [144, 228],
  matrix: [228, OPENER_DURATION],
} as const;
// Loop: the terminal fades to the backdrop, then the first frame fades in from it (a
// cross-dissolve of two dense frames reads as a muddle).
const LOOP_OUT = [298, 304] as const;
const LOOP_IN = [304, OPENER_DURATION - 1] as const;

const POP_AT = 66;
const POP_END = 98;
const HOVER_AT = 190;
const CLICK_AT = 202;

const BOX = { x: 24, y: BAND_H + 4, w: README_W - 48, h: README_H - BAND_H - 16 }; // 1232 x 610
const WIN = { bar: 30, input: 52, pad: 40 };
const AREA_H = BOX.h - WIN.bar - WIN.input; // 528
const COL_W = BOX.w - 2 * WIN.pad; // 1152
const TOP = { user1: 16, reply1: 76, user2: 478, reply2: 534 };
// The figure beat scrolls the reply to the top of the chat area and draws mintfig's
// chat-width (700 px) figure scaled up to the full area height: vector, so it stays crisp,
// and its smallest labels (min_text_px at 700 px) grow by the same factor.
const SCROLL2 = TOP.reply2;
const FIG = agentAssets.figure.readme;
const FIG_W = Math.floor((AREA_H * FIG.display.width_px) / FIG.display.height_px); // 1032
export const FIG_MIN_TEXT_PX = (FIG.display.min_text_px * FIG_W) / FIG.display.width_px; // 18.1
const FONT = 21;

const OPENER_CAPTIONS: Caption[] = [
  {
    at: OS.wall,
    eyebrow: "Before · plain text",
    accent: C.amber,
    title: `${agentAssets.chips.numbers_before} numbers in one paragraph.`,
    body: "Your agent ran the ablation, then buried the answer in prose.",
    pill: "Text",
  },
  {
    at: OS.chips,
    eyebrow: "mintchip · inline",
    accent: C.mint,
    title: "Numbers carry their own shape.",
    body: "Sparklines and 95% intervals sit in the sentence; click a chip for its bounds.",
    pill: "Chips",
  },
  {
    at: OS.table,
    eyebrow: "mintchip · table",
    accent: C.mint,
    title: "One table, one shared scale.",
    body: "Every interval sits on the same zero line, so warmup's crossing stands out.",
    pill: "Table",
  },
  {
    at: OS.figure,
    eyebrow: "mintfig · explain",
    accent: C.mint,
    title: "A figure headed by its takeaway.",
    body: "95% CIs, ±1 s.d. bands, direct labels. Hover a mark to read it, click to cite it.",
    pill: "Figure",
  },
  {
    at: OS.matrix,
    eyebrow: "mintfig · --matrix",
    accent: C.blue,
    title: "The same spec in a terminal.",
    body: "2×4 dot-matrix charts in 24-bit colour, for SSH, tmux and text-only agents.",
    pill: "Terminal",
  },
];

const WallText: React.FC<{ frame: number }> = ({ frame }) => {
  const text =
    "The ablation finished (5 seeds, 8k steps each). Retrieval did best: validation loss went from 1.84 to 1.32, " +
    "0.96, 0.74, 0.61, 0.52, 0.46, 0.43 and finally 0.42, which is inside the 0.38–0.48 target band, and accuracy " +
    "reached 0.82, a lift of +0.08 over the baseline (95% CI +0.05 to +0.11). The reranker reached 0.79 accuracy " +
    "(+0.05, 95% CI +0.02 to +0.08) with a final validation loss of 0.51. Warmup reached 0.75 (+0.01, 95% CI −0.02 " +
    "to +0.04), so its effect is not distinguishable from zero; its validation loss ended at 0.70. The baseline " +
    "reached 0.74 accuracy and a final validation loss of 0.78.";
  const parts = text.split(/([-+−]?\d+(?:\.\d+)?)/);
  let numIdx = 0;
  return (
    <p style={{ margin: 0, fontSize: FONT, lineHeight: 1.6, color: C.pageInk }}>
      {parts.map((p, i) => {
        if (!(i % 2)) return <span key={i}>{p}</span>;
        const lit = frame >= 2 + numIdx * 0.4;
        numIdx += 1;
        return (
          <span
            key={i}
            style={{
              background: lit ? "#FDE68A" : "transparent",
              borderRadius: 3,
              fontWeight: lit ? 650 : 400,
            }}
          >
            {p}
          </span>
        );
      })}
    </p>
  );
};

type Pt = { x: number; y: number; w: number; h: number };

const CursorIcon: React.FC<{ x: number; y: number; press: number }> = ({ x, y, press }) => (
  <svg
    width={30}
    height={35}
    viewBox="0 0 22 26"
    style={{
      position: "absolute",
      left: x - 4,
      top: y - 2,
      zIndex: 30,
      transform: `scale(${1 - press * 0.14})`,
      transformOrigin: "4px 2px",
    }}
  >
    <path
      d="M3 2 L3 21 L8 16.5 L11.5 24 L14.6 22.6 L11.2 15.3 L18 15.3 Z"
      fill="#111827"
      stroke="#FFFFFF"
      strokeWidth={1.8}
      strokeLinejoin="round"
    />
  </svg>
);

const relPos = (el: Element, root: HTMLElement): Pt => {
  const o = root.getBoundingClientRect();
  const s = o.width / root.offsetWidth || 1;
  const b = el.getBoundingClientRect();
  return { x: (b.left - o.left) / s, y: (b.top - o.top) / s, w: b.width / s, h: b.height / s };
};

function openerCursorAt(frame: number, pts: { chip?: Pt; mark?: Pt }) {
  const press = (at: number) => interpolate(frame, [at - 2, at, at + 3], [0, 1, 0], clamp);
  if (pts.chip && within(frame, [50, POP_END])) {
    const tx = pts.chip.x + pts.chip.w * 0.65;
    const ty = pts.chip.y + pts.chip.h * 0.55;
    const p = ramp(frame, 51, POP_AT - 2);
    return {
      x: interpolate(p, [0, 1], [tx + 160, tx]),
      y: interpolate(p, [0, 1], [ty + 110, ty]),
      press: press(POP_AT - 1),
    };
  }
  if (pts.mark && within(frame, [172, OS.matrix[0] - 2])) {
    const tx = pts.mark.x + pts.mark.w / 2;
    const ty = pts.mark.y + pts.mark.h / 2;
    const p = ramp(frame, 173, HOVER_AT);
    return {
      x: interpolate(p, [0, 1], [tx - 220, tx]),
      y: interpolate(p, [0, 1], [ty + 70, ty]),
      press: press(CLICK_AT),
    };
  }
  return null;
}

function openerInputText(frame: number) {
  const q = "Show the full ablation figure";
  if (frame >= 118 && frame < OS.figure[0]) {
    const n = Math.floor(interpolate(frame, [118, 136], [0, q.length], clamp));
    return { text: q.slice(0, n), active: true, cite: "" };
  }
  if (frame >= CLICK_AT + 2 && frame < OS.matrix[0]) {
    const follow = " does it hold at 10 seeds?";
    const n = Math.floor(interpolate(frame, [CLICK_AT + 6, CLICK_AT + 20], [0, follow.length], clamp));
    return { text: follow.slice(0, n) || "​", active: true, cite: FIG.cite };
  }
  return { text: "", active: false, cite: "" };
}

const OpenerChatWindow: React.FC<{ frame: number; opacity: number }> = ({ frame, opacity }) => {
  const col = useRef<HTMLDivElement>(null);
  const prose = useRef<HTMLDivElement>(null);
  const fig = useRef<HTMLDivElement>(null);
  const [pts, setPts] = useState<{ chip?: Pt; mark?: Pt; pop?: string }>({});
  const hoverKey = FIG.hover_key;

  useLayoutEffect(() => {
    if (!col.current) return;
    const root = col.current;
    const ciChip = prose.current?.querySelector(".mc-ci .mc-open");
    const pop = prose.current?.querySelector(".mc-ci .mc-pop");
    const marks = Array.from(fig.current?.querySelectorAll(`[data-mf="${hoverKey}"]`) ?? []);
    const mark = marks.find((m) => m.getBoundingClientRect().width > 0);
    setPts({
      chip: ciChip ? relPos(ciChip, root) : undefined,
      mark: mark ? relPos(mark, root) : undefined,
      pop: pop?.innerHTML,
    });
  }, [hoverKey]);

  // Drive the chip's open state, the figure's hover tooltip and its click-to-cite note.
  useLayoutEffect(() => {
    const ciOpen = prose.current?.querySelector<HTMLElement>(".mc-ci .mc-open");
    if (ciOpen) {
      const lit = frame >= POP_AT && frame < POP_END;
      ciOpen.style.textDecoration = lit ? "underline dotted 1.5px" : "none";
      ciOpen.style.textUnderlineOffset = ".22em";
      ciOpen.style.background = lit ? "#E8F4FD" : "transparent";
      ciOpen.style.borderRadius = "4px";
    }
    const R = fig.current?.querySelector<HTMLElement>(".mf-root");
    const tip = R?.querySelector<HTMLElement>(".mf-tip");
    const note = R?.querySelector<HTMLElement>(".mf-note");
    const marks = Array.from(R?.querySelectorAll(`[data-mf="${hoverKey}"]`) ?? []);
    const mark = marks.find((m) => m.getBoundingClientRect().width > 0);
    if (R && tip && mark) {
      const on = frame >= HOVER_AT && frame < OS.matrix[0];
      tip.hidden = !on;
      (mark as SVGElement).style.stroke = on ? "var(--mf-ui-ink)" : "";
      (mark as SVGElement).style.strokeWidth = on ? "1.5" : "";
      if (on) {
        tip.textContent = mark.getAttribute("aria-label");
        const b = relPos(mark, R);
        const x = b.x + b.w / 2 - tip.offsetWidth / 2;
        const y = b.y - tip.offsetHeight - 9;
        tip.style.left = `${Math.max(0, Math.min(x, R.clientWidth - tip.offsetWidth))}px`;
        tip.style.top = `${y < 0 ? b.y + b.h + 9 : y}px`;
      }
    }
    if (note) {
      note.textContent = frame >= CLICK_AT && frame < OS.matrix[0] ? `copied: ${FIG.cite}` : "";
      note.style.color = "#0E7A57";
      note.style.fontWeight = "650";
    }
  }, [frame, hoverKey]);

  const wallOut = 1 - ramp(frame, OS.chips[0] - 2, OS.chips[0] + 4);
  const upgradedIn = ramp(frame, OS.chips[0] - 2, OS.chips[0] + 4);
  const tableHi = ramp(frame, OS.table[0], OS.table[0] + 7) * (1 - ramp(frame, OS.table[1] - 4, OS.table[1]));
  const scroll = SCROLL2 * ramp(frame, OS.figure[0], OS.figure[0] + 12);
  const user2In = ramp(frame, OS.figure[0], OS.figure[0] + 6);
  const reply2In = ramp(frame, OS.figure[0] + 6, OS.figure[0] + 14);
  const cur = openerCursorAt(frame, pts);
  const typed = openerInputText(frame);

  const bubble = (text: string) => (
    <div
      style={{
        background: C.bubble,
        borderRadius: 18,
        padding: "9px 17px",
        fontSize: FONT,
        color: C.pageInk,
      }}
    >
      {text}
    </div>
  );

  return (
    <div
      data-mc-scheme="light"
      data-mf-scheme="light"
      style={{
        position: "absolute",
        left: BOX.x,
        top: BOX.y,
        width: BOX.w,
        height: BOX.h,
        background: C.page,
        borderRadius: 14,
        border: `1.5px solid ${C.line}`,
        overflow: "hidden",
        color: C.pageInk,
        fontFamily: UI,
        boxSizing: "border-box",
        opacity,
      }}
    >
      <style>
        {agentAssets.chips.css}
        {`
          .readme-table-box table.mc-table { width: 100%; font-size: ${FONT}px; }
          .readme-table-box.is-hi tbody tr:nth-child(3) td { background: #FEF3C7; }
          .readme-table-box.is-hi tbody tr:nth-child(3) td:first-child { border-radius: 6px 0 0 6px; font-weight: 650; }
          .readme-table-box.is-hi tbody tr:nth-child(3) td:last-child { border-radius: 0 6px 6px 0; }
          .readme-fig .mf-ctrl, .readme-fig .mf-foot { display: none !important; }
          .readme-fig .mf-root { max-width: none !important; width: ${FIG_W}px !important; }
          .readme-fig .mf-tip { font-size: 21px !important; padding: 5px 11px !important; }
        `}
      </style>

      {/* Window title bar */}
      <div
        style={{
          height: WIN.bar,
          borderBottom: `1px solid ${C.pageLine}`,
          display: "flex",
          alignItems: "center",
          padding: "0 16px",
          gap: 8,
          background: "#F6F8FA",
        }}
      >
        {["#FF5F57", "#FEBC2E", "#28C840"].map((c) => (
          <span key={c} style={{ width: 12, height: 12, borderRadius: 6, background: c, display: "inline-block" }} />
        ))}
        <span style={{ flex: 1, textAlign: "center", fontSize: 17, fontWeight: 500, color: C.pageMuted, marginRight: 52 }}>
          agent · ablation study (synthetic data)
        </span>
      </div>

      {/* Chat area */}
      <div style={{ position: "absolute", top: WIN.bar, left: 0, right: 0, height: AREA_H, overflow: "hidden" }}>
        <div ref={col} style={{ position: "absolute", left: WIN.pad, width: COL_W, top: -scroll }}>
          <div style={{ position: "absolute", top: TOP.user1, right: 0 }}>{bubble("How did the ablation go?")}</div>

          <div style={{ position: "absolute", top: TOP.reply1, left: 0, right: 0 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 9, fontSize: 17, fontWeight: 700, color: C.pageMuted, marginBottom: 8 }}>
              <span style={{ width: 19, height: 19, borderRadius: 5, background: C.mintDark, display: "inline-block" }} />
              Agent
            </div>
            <div style={{ position: "relative" }}>
              {frame < OS.chips[0] + 6 && (
                <div style={{ position: "absolute", inset: 0, opacity: wallOut }}>
                  <WallText frame={frame} />
                </div>
              )}
              <div style={{ opacity: upgradedIn }}>
                <div ref={prose}>
                  <Html
                    html={`<p style="margin:0;font-size:${FONT}px;line-height:1.6;color:#1A1D21">${agentAssets.chips.prose_html}</p>`}
                  />
                </div>
                <div
                  className={`readme-table-box${tableHi > 0.35 ? " is-hi" : ""}`}
                  style={{
                    marginTop: 14,
                    marginLeft: -14,
                    marginRight: -14,
                    padding: "10px 14px 12px",
                    borderRadius: 10,
                    background: "#FFFFFF",
                    border: `2px solid rgba(20, 158, 112, ${tableHi})`,
                    position: "relative",
                  }}
                >
                  <Html html={agentAssets.chips.table_html} />
                </div>
              </div>
            </div>
          </div>

          {/* Second exchange: the mintfig figure (wide layout, forced to its 1280 px variant) */}
          <div
            style={{
              position: "absolute",
              top: TOP.user2,
              right: 0,
              opacity: user2In,
              transform: `translateY(${(1 - user2In) * 10}px)`,
            }}
          >
            {bubble("Show the full ablation figure")}
          </div>
          <div style={{ position: "absolute", top: TOP.reply2, left: 0, right: 0, opacity: reply2In }}>
            <div ref={fig} className="readme-fig">
              <Html html={FIG.fragment} />
            </div>
          </div>

          {pts.chip && pts.pop && within(frame, [POP_AT, POP_END]) && (
            <div
              style={{
                position: "absolute",
                left: Math.min(pts.chip.x, COL_W - 400),
                top: pts.chip.y + pts.chip.h + 8,
                padding: "9px 14px",
                maxWidth: 400,
                border: "2px solid #149E70",
                borderRadius: 8,
                background: "#FFFFFF",
                color: C.pageInk,
                fontSize: 20,
                lineHeight: 1.45,
                zIndex: 20,
                opacity: ramp(frame, POP_AT, POP_AT + 3),
              }}
              dangerouslySetInnerHTML={{ __html: pts.pop }}
            />
          )}

          {cur && <CursorIcon x={cur.x} y={cur.y} press={cur.press} />}
        </div>
      </div>

      {/* Chat input */}
      <div
        style={{
          position: "absolute",
          bottom: 0,
          left: 0,
          right: 0,
          height: WIN.input,
          padding: "8px 24px 12px",
          boxSizing: "border-box",
          background: "#FFFFFF",
          borderTop: `1px solid ${C.pageLine}`,
        }}
      >
        <div
          style={{
            height: "100%",
            border: `1.5px solid ${typed.active ? "#3B82F6" : C.pageLine}`,
            borderRadius: 10,
            display: "flex",
            alignItems: "center",
            padding: "0 14px",
            fontSize: 20,
            color: typed.text ? C.pageInk : "#8A94A3",
            whiteSpace: "nowrap",
            overflow: "hidden",
          }}
        >
          {typed.text ? (
            <span>
              {typed.cite && (
                <span
                  style={{
                    background: "#E8F0FC",
                    color: "#1E40AF",
                    borderRadius: 5,
                    padding: "2px 8px",
                    fontFamily: MONO,
                    fontSize: 18,
                    fontWeight: 600,
                    marginRight: 4,
                  }}
                >
                  {typed.cite}
                </span>
              )}
              {typed.text}
              {typed.active && <span style={{ opacity: Math.floor(frame / 5) % 2 ? 0 : 1 }}>▍</span>}
            </span>
          ) : (
            "Message your agent…"
          )}
        </div>
      </div>
    </div>
  );
};

// The terminal window is the real `mintfig show --matrix` output rendered 1:1 by
// make_agent_assets.py (1248 px wide, 19 px cells); its empty title bar is drawn over here.
const MATRIX_PNG = { w: agentAssets.figure.matrix_px[0], h: agentAssets.figure.matrix_px[1], bar: 40 };

const OpenerMatrixPane: React.FC<{ frame: number }> = ({ frame }) => {
  if (frame < OS.matrix[0] - 2) return null;
  const start = OS.matrix[0];
  const inP = ramp(frame, start - 2, start + 6) * (1 - ramp(frame, ...LOOP_OUT));
  const cmd = agentAssets.figure.matrix_cmd;
  const typedLen = Math.floor(interpolate(frame, [start + 2, start + 12], [0, cmd.length], clamp));
  const bodyIn = ramp(frame, start + 10, start + 16);
  const left = (README_W - MATRIX_PNG.w) / 2;
  const top = BOX.y + (BOX.h - MATRIX_PNG.h) / 2;

  return (
    <div
      style={{
        position: "absolute",
        left,
        top,
        width: MATRIX_PNG.w,
        height: MATRIX_PNG.h,
        borderRadius: 14,
        overflow: "hidden",
        background: "#0F1715",
        border: "1.5px solid #2A423A",
        boxSizing: "border-box",
        opacity: inP,
      }}
    >
      <Img
        src={staticFile(agentAssets.figure.matrix_png)}
        style={{ position: "absolute", left: -1.5, top: -1.5, width: MATRIX_PNG.w, opacity: bodyIn }}
      />
      <div
        style={{
          position: "absolute",
          left: 0,
          top: 0,
          right: 0,
          height: MATRIX_PNG.bar,
          background: "#16231F",
          borderBottom: "1px solid #1E302A",
          display: "flex",
          alignItems: "center",
          gap: 9,
          padding: "0 16px",
          fontFamily: MONO,
          fontSize: 19,
          color: "#E8F1EE",
          whiteSpace: "nowrap",
        }}
      >
        {["#E06C62", "#E5B567", "#38DDA9"].map((c) => (
          <span key={c} style={{ width: 12, height: 12, borderRadius: 6, background: c, display: "inline-block" }} />
        ))}
        <span style={{ marginLeft: 18, color: "#38DDA9", fontWeight: 700 }}>$</span>
        <span>{cmd.slice(0, typedLen)}</span>
        {typedLen < cmd.length && <span style={{ color: "#38DDA9" }}>▍</span>}
      </div>
    </div>
  );
};

export const ReadmeOpener: React.FC = () => {
  const frame = useCurrentFrame();
  const looping = frame >= LOOP_IN[0];
  const chatFrame = looping ? 0 : frame;
  const chatOpacity = looping ? ramp(frame, ...LOOP_IN) : 1 - ramp(frame, OS.matrix[0] - 2, OS.matrix[0] + 6);

  let active = OPENER_CAPTIONS.findIndex((c) => within(frame, c.at));
  if (active < 0) active = OPENER_CAPTIONS.length - 1;
  const [a, b] = OPENER_CAPTIONS[active].at;
  let capOpacity = (active === 0 ? 1 : ramp(frame, a, a + 6)) * (b >= OPENER_DURATION ? 1 : 1 - ramp(frame, b - 4, b));
  if (looping) {
    active = 0;
    capOpacity = ramp(frame, ...LOOP_IN);
  } else if (active === OPENER_CAPTIONS.length - 1) {
    capOpacity *= 1 - ramp(frame, ...LOOP_OUT);
  }

  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <CaptionBand captions={OPENER_CAPTIONS} active={active} opacity={capOpacity} brand="mintfig + mintchip" />
      <OpenerChatWindow frame={chatFrame} opacity={chatOpacity} />
      <OpenerMatrixPane frame={frame} />
    </AbsoluteFill>
  );
};

// ============================================================================
// 2. README CHECK: broken Matplotlib -> `mintfig check` -> fixed figure ->
//    mint.explain version -> figure-bench v0.1 first-submit rates
// ============================================================================

const CS = {
  before: [0, 60],
  check: [60, 150],
  after: [150, 200],
  explain: [200, 246],
  stats: [246, CHECK_DURATION],
} as const;

const BadgePill: React.FC<{ children: React.ReactNode; color?: string }> = ({ children, color = C.mint }) => (
  <div
    style={{
      display: "inline-flex",
      alignItems: "center",
      gap: 10,
      padding: "6px 18px",
      borderRadius: 999,
      background: C.panel,
      border: `1.5px solid ${color}`,
      color,
      fontFamily: MONO,
      fontSize: 18,
      fontWeight: 700,
      letterSpacing: 0.6,
      textTransform: "uppercase",
    }}
  >
    <span style={{ width: 10, height: 10, borderRadius: 5, background: color }} />
    {children}
  </div>
);

const FlatCard: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({ children, style }) => (
  <div
    style={{
      background: "#FFFFFF",
      borderRadius: 12,
      border: `1.5px solid ${C.line}`,
      padding: 10,
      position: "relative",
      boxSizing: "border-box",
      ...style,
    }}
  >
    {children}
  </div>
);

const fadeFor = (frame: number, [a, b]: readonly [number, number], last = false) =>
  (a === 0 ? 1 : ramp(frame, a, a + 6)) * (last ? 1 : 1 - ramp(frame, b - 5, b));

// Colour a `mintfig check` report line by what it is.
function reportStyle(line: string): { color: string; bold?: boolean; bg?: string } {
  const t = line.trim();
  if (/: FIX FIRST$/.test(t)) return { color: C.red, bold: true };
  if (/: SHIP$/.test(t)) return { color: C.mint, bold: true };
  if (/NOT FOUND/.test(t)) return { color: C.red, bold: true, bg: "#2B1524" };
  if (/: found \(/.test(t)) return { color: C.mint, bold: true, bg: "#112D29" };
  if (t.startsWith("error ")) return { color: C.red };
  if (t.startsWith("warning ")) return { color: C.amber };
  if (t.startsWith("fix:")) return { color: C.mint };
  if (t.startsWith("read at")) return { color: C.muted };
  return { color: C.ink };
}

const TermWindow: React.FC<{
  frame: number;
  command: string;
  typeFrom: number;
  lines: string[];
  linesFrom: number;
  step: number;
  fontSize: number;
  width: number;
  title?: string;
  bar?: boolean;
}> = ({ frame, command, typeFrom, lines, linesFrom, step, fontSize, width, title = "zsh — plot.py", bar = true }) => {
  const typed = Math.round(interpolate(frame, [typeFrom, typeFrom + 8], [0, command.length], clamp));
  return (
    <div
      style={{
        width,
        background: C.term,
        border: `1.5px solid ${C.line}`,
        borderRadius: 12,
        overflow: "hidden",
        fontFamily: MONO,
        boxSizing: "border-box",
      }}
    >
      {bar && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            padding: "10px 16px",
            borderBottom: `1px solid ${C.line}`,
            background: C.termBar,
          }}
        >
          {["#FF5F57", "#FEBC2E", "#28C840"].map((c) => (
            <div key={c} style={{ width: 12, height: 12, borderRadius: 6, background: c }} />
          ))}
          <span style={{ color: C.muted, fontSize: 17, marginLeft: 10, fontFamily: SANS }}>{title}</span>
        </div>
      )}
      <div style={{ padding: "14px 18px 16px", fontSize, lineHeight: 1.5, color: C.ink, whiteSpace: "pre" }}>
        <div>
          <span style={{ color: C.mint, fontWeight: 700 }}>$ </span>
          {command.slice(0, typed)}
          {typed < command.length && <span style={{ color: C.ink }}>▌</span>}
        </div>
        {lines.map((l, i) => {
          const s = reportStyle(l);
          const at = linesFrom + i * step;
          return (
            <div
              key={i}
              style={{
                opacity: ramp(frame, at, at + 3),
                color: s.color,
                fontWeight: s.bold ? 700 : 400,
                background: s.bg,
                borderRadius: 6,
                margin: s.bg ? "1px -8px" : undefined,
                padding: s.bg ? "0 8px" : undefined,
              }}
            >
              {l}
            </div>
          );
        })}
      </div>
    </div>
  );
};

const MARKS = checkAssets.before.marks;
const DEFECTS = [
  { at: MARKS.claim, label: "Headline says 12 points; the data says 8.", color: C.red, t: 6 },
  { at: MARKS.axis, label: "Value axis starts at 0.6, so the bars exaggerate the gaps.", color: C.red, t: 14 },
  { at: MARKS.text, label: "Labels are 8.1 px tall in a 700 px chat column.", color: C.amber, t: 22 },
];

const CheckSceneBefore: React.FC<{ frame: number }> = ({ frame }) => (
  <AbsoluteFill
    style={{
      alignItems: "center",
      justifyContent: "center",
      gap: 20,
      opacity: fadeFor(frame, CS.before),
      fontFamily: SANS,
    }}
  >
    <BadgePill color={C.amber}>Plain Matplotlib · what agents ship today</BadgePill>
    <FlatCard style={{ width: 1140, padding: 8 }}>
      <div style={{ position: "relative" }}>
        <Img src={staticFile("before.png")} style={{ width: "100%", display: "block", borderRadius: 6 }} />
        {DEFECTS.map((d, i) => {
          const p = ramp(frame, d.t, d.t + 5);
          return (
            <div
              key={d.label}
              style={{
                position: "absolute",
                left: `${d.at[0] * 100}%`,
                top: `${d.at[1] * 100}%`,
                width: 58,
                height: 58,
                marginLeft: -29,
                marginTop: -29,
                borderRadius: 29,
                border: `4px solid ${d.color}`,
                opacity: p,
                transform: `scale(${0.65 + 0.35 * p})`,
              }}
            >
              <span
                style={{
                  position: "absolute",
                  top: -14,
                  right: -14,
                  width: 26,
                  height: 26,
                  borderRadius: 13,
                  background: d.color,
                  color: C.bg,
                  fontSize: 16,
                  fontWeight: 800,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                {i + 1}
              </span>
            </div>
          );
        })}
      </div>
    </FlatCard>
    <div style={{ display: "flex", gap: 16, width: 1140 }}>
      {DEFECTS.map((d, i) => {
        const p = ramp(frame, d.t + 1, d.t + 7);
        return (
          <div
            key={d.label}
            style={{
              flex: 1,
              display: "flex",
              alignItems: "center",
              gap: 12,
              padding: "12px 14px",
              borderRadius: 12,
              background: C.panel,
              border: `1.5px solid ${C.line}`,
              opacity: p,
              transform: `translateY(${(1 - p) * 10}px)`,
            }}
          >
            <span
              style={{
                flex: "0 0 auto",
                width: 32,
                height: 32,
                borderRadius: 16,
                background: d.color,
                color: C.bg,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontWeight: 800,
                fontSize: 18,
              }}
            >
              {i + 1}
            </span>
            <span style={{ color: C.ink, fontSize: 21, fontWeight: 650, lineHeight: 1.25 }}>{d.label}</span>
          </div>
        );
      })}
    </div>
  </AbsoluteFill>
);

const CheckSceneAudit: React.FC<{ frame: number }> = ({ frame }) => {
  const f0 = CS.check[0];
  const lines = checkAssets.before.screen;
  const pillIn = ramp(frame, f0 + 12 + lines.length * 3 + 6, f0 + 12 + lines.length * 3 + 12);
  return (
    <AbsoluteFill
      style={{
        alignItems: "center",
        justifyContent: "center",
        gap: 22,
        opacity: fadeFor(frame, CS.check),
        fontFamily: SANS,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 12, fontFamily: MONO, fontSize: 19 }}>
        <span style={{ color: C.muted, fontFamily: SANS, fontSize: 21, marginRight: 4 }}>The same audit from</span>
        {[
          ["Python", "mint.check(fig)"],
          ["CLI", "mintfig check plot.py"],
          ["MCP", "mint_check"],
        ].map(([k, v]) => (
          <span
            key={k}
            style={{ padding: "6px 14px", borderRadius: 9, background: C.panel, border: `1.5px solid ${C.line}` }}
          >
            <span style={{ color: C.blue, fontWeight: 700 }}>{k}</span>
            <span style={{ color: C.ink, marginLeft: 10 }}>{v}</span>
          </span>
        ))}
      </div>
      <TermWindow
        frame={frame}
        command="mintfig check plot.py"
        typeFrom={f0 + 2}
        lines={lines}
        linesFrom={f0 + 12}
        step={3}
        fontSize={21}
        width={1210}
      />
      <div
        style={{
          opacity: pillIn,
          transform: `translateY(${(1 - pillIn) * 8}px)`,
          padding: "10px 26px",
          borderRadius: 999,
          background: C.panel,
          border: `1.5px solid ${C.mint}`,
          color: C.ink,
          fontSize: 26,
          fontWeight: 700,
        }}
      >
        Reads the numbers back out of the plot and checks the headline against them.
      </div>
    </AbsoluteFill>
  );
};

const CheckSceneAfter: React.FC<{ frame: number }> = ({ frame }) => {
  const f0 = CS.after[0];
  const shipP = ramp(frame, f0 + 16, f0 + 22);
  return (
    <AbsoluteFill
      style={{
        alignItems: "center",
        justifyContent: "center",
        gap: 14,
        opacity: fadeFor(frame, CS.after),
        fontFamily: SANS,
      }}
    >
      <BadgePill color={C.mint}>After the fix hints · still plain Matplotlib</BadgePill>
      <FlatCard style={{ width: 1100, padding: 8 }}>
        <Img src={staticFile("after.png")} style={{ width: "100%", display: "block", borderRadius: 6 }} />
        <div
          style={{
            position: "absolute",
            top: -50, // beside the beat's badge row, clear of the figure's title
            right: 0,
            background: C.mint,
            color: C.bg,
            fontWeight: 800,
            fontSize: 24,
            padding: "5px 18px",
            borderRadius: 999,
            opacity: shipP,
            transform: `scale(${0.8 + 0.2 * shipP})`,
          }}
        >
          ✓ ship
        </div>
      </FlatCard>
      <TermWindow
        frame={frame}
        command="mintfig check plot.py"
        typeFrom={f0 + 2}
        lines={checkAssets.after.screen}
        linesFrom={f0 + 11}
        step={2}
        fontSize={21}
        width={1100}
        bar={false}
      />
    </AbsoluteFill>
  );
};

const CheckSceneExplain: React.FC<{ frame: number }> = ({ frame }) => (
  <AbsoluteFill
    style={{
      alignItems: "center",
      justifyContent: "center",
      gap: 22,
      opacity: fadeFor(frame, CS.explain),
      fontFamily: SANS,
    }}
  >
    <BadgePill color={C.blue}>Or let mintfig draw it · message-first by default</BadgePill>
    <FlatCard style={{ width: 1120, padding: 12 }}>
      <Img src={staticFile("mintfig.png")} style={{ width: "100%", display: "block", borderRadius: 6 }} />
    </FlatCard>
    <div
      style={{
        background: C.term,
        border: `1.5px solid ${C.line}`,
        borderRadius: 10,
        padding: "12px 24px",
        fontFamily: MONO,
        fontSize: 21,
        color: C.ink,
        lineHeight: 1.5,
        whiteSpace: "pre",
      }}
    >
      <span style={{ color: C.blue }}>mint.explain</span>(
      <span style={{ color: C.mint }}>"{checkAssets.mintfig.takeaway}"</span>,
      {"\n    "}
      <span style={{ color: C.blue }}>mint.compare</span>(acc, error=ci, error_label=
      <span style={{ color: C.mint }}>"95% CI, 5 seeds"</span>))
    </div>
  </AbsoluteFill>
);

const ARM_COLOR: Record<string, string> = { mintfig: C.mint, hook: C.blue, coached: C.amber, default: C.red };

const CheckSceneStats: React.FC<{ frame: number }> = ({ frame }) => {
  const f0 = CS.stats[0];
  const b = checkAssets.bench;
  const finals = b.arms.filter((a) => a.final !== null);
  return (
    <AbsoluteFill
      style={{
        alignItems: "center",
        justifyContent: "center",
        gap: 20,
        opacity: fadeFor(frame, CS.stats, true),
        fontFamily: SANS,
      }}
    >
      <BadgePill color={C.mint}>
        figure-bench v{b.bench_version} · {b.tasks} tasks · {b.model}
      </BadgePill>
      <div style={{ width: 1100 }}>
        <div style={{ color: C.ink, fontSize: 36, fontWeight: 780, marginBottom: 22 }}>
          Figures free of layout defects on the first submit
        </div>
        {b.arms.map((arm, i) => {
          const p = ramp(frame, f0 + 4 + i * 3, f0 + 18 + i * 3);
          const color = ARM_COLOR[arm.key];
          return (
            <div key={arm.key} style={{ display: "flex", alignItems: "center", gap: 18, marginBottom: 16 }}>
              <div style={{ width: 320, color: C.ink, fontSize: 25, fontWeight: 600, textAlign: "right" }}>
                {arm.label}
              </div>
              <div style={{ flex: 1, height: 48, background: "#16213B", borderRadius: 8, overflow: "hidden" }}>
                <div style={{ width: `${arm.first * p}%`, height: "100%", background: color, borderRadius: 8 }} />
              </div>
              <div
                style={{
                  width: 104,
                  color,
                  fontSize: 36,
                  fontWeight: 800,
                  fontVariantNumeric: "tabular-nums",
                }}
              >
                {Math.round(arm.first * p)}%
              </div>
            </div>
          );
        })}
        <div style={{ color: C.muted, fontSize: 22, marginTop: 16, lineHeight: 1.45, opacity: ramp(frame, f0 + 22, f0 + 28) }}>
          After check feedback and retries:{" "}
          {finals.map((a, i) => (
            <span key={a.key}>
              {i ? ", " : ""}
              {a.label} {a.final}%
            </span>
          ))}
          . The other two arms get no feedback, so their final rates are not comparable.
        </div>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginTop: 14,
            fontFamily: MONO,
            opacity: ramp(frame, f0 + 22, f0 + 28),
          }}
        >
          <span style={{ color: "#7F8BA6", fontSize: 18 }}>
            synthetic tasks · one model · grader written by this project
          </span>
          <span style={{ color: C.mint, fontSize: 24, fontWeight: 700 }}>pip install mintfig</span>
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const ReadmeCheck: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill style={{ background: C.bg }}>
      {within(frame, CS.before) && <CheckSceneBefore frame={frame} />}
      {within(frame, CS.check) && <CheckSceneAudit frame={frame} />}
      {within(frame, CS.after) && <CheckSceneAfter frame={frame} />}
      {within(frame, CS.explain) && <CheckSceneExplain frame={frame} />}
      {frame >= CS.stats[0] && <CheckSceneStats frame={frame} />}
    </AbsoluteFill>
  );
};

export const ReadmeGifsRoot: React.FC = () => (
  <>
    <Composition
      id="ReadmeOpener"
      component={ReadmeOpener}
      width={README_W}
      height={README_H}
      fps={README_FPS}
      durationInFrames={OPENER_DURATION}
    />
    <Composition
      id="ReadmeCheck"
      component={ReadmeCheck}
      width={README_W}
      height={README_H}
      fps={README_FPS}
      durationInFrames={CHECK_DURATION}
    />
  </>
);
