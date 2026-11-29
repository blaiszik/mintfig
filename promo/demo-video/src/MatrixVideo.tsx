import React from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import shots from "./matrix_assets.json";

// Terminal dot-matrix showcase. Every terminal window is the real stdout of the command
// on its first row, run in gallery/output/terminal (the window title) by
// make_matrix_video.py; the PNG is the real `mintfig explain` output of the same spec.
// Authored at 1280x720 (the README GIF, terminal text 1:1); larger frames scale up.

export const MATRIX_SECONDS = 19.2;
export const MATRIX_FPS = 30;
export const MATRIX_DURATION = Math.round(MATRIX_SECONDS * MATRIX_FPS);

const BEATS = [3.5, 4.5, 3.4, 5.2, 2.6] as const; // seconds; sums to MATRIX_SECONDS

const C = {
  bg: "#09110F",
  term: "#0F1715",
  border: "#2A423A",
  ink: "#EEF5F2",
  muted: "#8FA9A0",
  mint: "#38DDA9",
  mintDeep: "#149E70",
};

const SANS = '-apple-system, "SF Pro Display", "Helvetica Neue", Helvetica, Arial, sans-serif';
const SERIF = 'Georgia, "Newsreader", "Source Serif 4", serif';
const MONO = '"SF Mono", Menlo, "JetBrains Mono", Consolas, monospace';

const CLAMP = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const EASE = Easing.bezier(0.16, 1, 0.3, 1);

type Shot = {
  src: string;
  w: number;
  h: number;
  rows?: number;
  textTop?: number;
  rowH?: number;
  command: string;
};
const S = shots as Record<string, Shot>;

const sec = (fps: number, t: number) => Math.round(t * fps);

// A terminal PNG at 1:1. The title bar and prompt row show at once; the output below
// prints top to bottom between `from` and `from + dur` (in frames).
const Terminal: React.FC<{
  shot: Shot;
  x: number;
  y: number;
  from?: number;
  dur?: number;
}> = ({ shot, x, y, from = 0, dur = 0 }) => {
  const frame = useCurrentFrame();
  const top = (shot.textTop ?? 0) + (shot.rowH ?? 0); // below the prompt row
  const p = dur > 0 ? interpolate(frame, [from, from + dur], [0, 1], { ...CLAMP, easing: EASE }) : 1;
  const shown = top + p * (shot.h - top);
  return (
    <div style={{ position: "absolute", left: x, top: y, width: shot.w, height: shot.h }}>
      <div
        style={{
          position: "absolute",
          inset: 14,
          borderRadius: 14,
          background: C.term,
          border: `1.5px solid ${C.border}`,
        }}
      />
      <Img
        src={staticFile(shot.src)}
        style={{
          position: "absolute",
          inset: 0,
          width: shot.w,
          height: shot.h,
          clipPath: p >= 1 ? undefined : `inset(0 0 ${shot.h - shown}px 0)`,
        }}
      />
    </div>
  );
};

const Caption: React.FC<{ children: React.ReactNode; size?: number; style?: React.CSSProperties }> = ({
  children,
  size = 30,
  style,
}) => (
  <div
    style={{
      fontFamily: SANS,
      fontSize: size,
      fontWeight: 800,
      color: C.ink,
      letterSpacing: -0.4,
      lineHeight: 1.15,
      ...style,
    }}
  >
    {children}
  </div>
);

const Sub: React.FC<{ children: React.ReactNode; style?: React.CSSProperties }> = ({ children, style }) => (
  <span style={{ fontFamily: SANS, fontSize: 22, fontWeight: 500, color: C.muted, ...style }}>{children}</span>
);

const Flag: React.FC<{ children: React.ReactNode }> = ({ children }) => (
  <span style={{ fontFamily: MONO, color: C.mint, fontWeight: 700 }}>{children}</span>
);

const Wordmark: React.FC<{ size: number }> = ({ size }) => (
  <div style={{ display: "inline-flex", alignItems: "center", gap: size * 0.24, fontFamily: SANS }}>
    <div
      style={{
        width: size * 0.86,
        height: size * 0.86,
        borderRadius: size * 0.22,
        background: `linear-gradient(135deg, ${C.mint}, ${C.mintDeep})`,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      <svg width={size * 0.52} height={size * 0.52} viewBox="0 0 24 24">
        <path d="M4 20V11M10 20V6M16 20v-6" stroke={C.bg} strokeWidth={3.2} strokeLinecap="round" />
        <path
          d="M14.5 6.5l2.2 2.2L21 4.4"
          stroke={C.bg}
          strokeWidth={2.6}
          fill="none"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
    <span style={{ color: C.ink, fontSize: size, fontWeight: 800, letterSpacing: -size * 0.03 }}>mintfig</span>
  </div>
);

// Beat 1: the payoff at frame 0 — a full chart, drawn in text.
const BeatHook: React.FC = () => {
  const t = S.trend;
  return (
    <AbsoluteFill>
      <div
        style={{
          position: "absolute",
          left: 110,
          right: 110,
          top: 12,
          display: "flex",
          alignItems: "baseline",
          justifyContent: "space-between",
        }}
      >
        <Caption>
          Real charts in a plain terminal <Sub>· over SSH, in CI logs, in text-only agents</Sub>
        </Caption>
        <Wordmark size={26} />
      </div>
      <Terminal shot={t} x={(1280 - t.w) / 2} y={720 - t.h - 4} />
    </AbsoluteFill>
  );
};

// Beat 2: one spec, two surfaces.
const BeatTwoSurfaces: React.FC = () => {
  const { fps } = useVideoConfig();
  const term = S.scatter_narrow;
  const png = S.scatter_png;
  const colW = 1280 - term.w - 52;
  const imgW = colW - 20;
  return (
    <AbsoluteFill>
      <div style={{ position: "absolute", left: 40, top: 34, width: colW, display: "flex", flexDirection: "column" }}>
        <Caption size={32}>One spec, two surfaces</Caption>
        <Sub style={{ marginTop: 8, lineHeight: 1.3, fontSize: 21 }}>
          The same JSON as a PNG for the PR, and as text for the terminal.
        </Sub>
        <div style={{ marginTop: 18, fontFamily: MONO, fontSize: 17, lineHeight: 1.35, color: C.ink }}>
          <span style={{ color: C.mint, fontWeight: 700 }}>$</span> {png.command}
        </div>
        <div
          style={{
            marginTop: 12,
            padding: 10,
            borderRadius: 14,
            background: C.term,
            border: `1.5px solid ${C.border}`,
            width: imgW + 20,
            boxSizing: "border-box",
          }}
        >
          <Img src={staticFile(png.src)} style={{ width: imgW - 2, display: "block", borderRadius: 6 }} />
        </div>
      </div>
      <Terminal shot={term} x={1280 - term.w - 6} y={(720 - term.h) / 2} from={-sec(fps, 0.1)} dur={sec(fps, 0.6)} />
    </AbsoluteFill>
  );
};

// Beat 3: another form, full size — a 24-bit colour heatmap.
const BeatHeatmap: React.FC = () => {
  const { fps } = useVideoConfig();
  const h = S.heatmap;
  return (
    <AbsoluteFill>
      <div style={{ position: "absolute", left: (1280 - h.w) / 2 + 14, top: 46 }}>
        <Caption size={32}>Heatmaps in 24-bit colour</Caption>
        <Sub style={{ display: "block", marginTop: 8 }}>Every cell carries its share and its count.</Sub>
      </div>
      <Terminal shot={h} x={(1280 - h.w) / 2} y={150} from={-sec(fps, 0.1)} dur={sec(fps, 0.5)} />
    </AbsoluteFill>
  );
};

// Beat 4: the same scatter, then colour off — glyphs carry the series.
const BeatMono: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const col = S.scatter;
  const mono = S.scatter_mono;
  const x = (1280 - col.w) / 2;
  const y = 720 - col.h - 4;
  const wipeFrom = sec(fps, 1.7);
  const wipe = interpolate(frame, [wipeFrom, wipeFrom + sec(fps, 0.7)], [0, 1], { ...CLAMP, easing: EASE });
  const edge = 14 + wipe * (col.w - 28);
  return (
    <AbsoluteFill>
      <div style={{ position: "absolute", left: x + 14, top: 12 }}>
        {frame < wipeFrom ? (
          <Caption>
            Scatter, OLS fit and Pareto frontier <Sub>· 86 columns of text</Sub>
          </Caption>
        ) : (
          <Caption>
            <Flag>--no-color</Flag> keeps every series apart <Sub>· ● ■ ▲ glyphs, not hues</Sub>
          </Caption>
        )}
      </div>
      <Terminal shot={col} x={x} y={y} from={0} dur={sec(fps, 0.5)} />
      {wipe > 0 && (
        <div style={{ position: "absolute", left: x, top: y, width: mono.w, height: mono.h }}>
          <Img
            src={staticFile(mono.src)}
            style={{
              position: "absolute",
              inset: 0,
              width: mono.w,
              height: mono.h,
              clipPath: wipe >= 1 ? undefined : `inset(0 ${mono.w - edge}px 0 0)`,
            }}
          />
          {wipe < 1 && (
            <div
              style={{
                position: "absolute",
                left: edge - 1,
                top: 14,
                width: 3,
                height: mono.h - 28,
                background: C.mint,
              }}
            />
          )}
        </div>
      )}
    </AbsoluteFill>
  );
};

// Beat 5: one command that works today.
const BeatEnd: React.FC = () => (
  <AbsoluteFill style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 26 }}>
    <Wordmark size={56} />
    <div style={{ fontFamily: SERIF, fontSize: 42, fontWeight: 700, color: C.ink, textAlign: "center" }}>
      2×4 dot-matrix charts, wherever there is only text.
    </div>
    <div
      style={{
        padding: "18px 40px",
        borderRadius: 16,
        background: "#0E1D18",
        border: `2px solid ${C.mint}`,
        fontFamily: MONO,
        fontSize: 34,
        fontWeight: 700,
        color: C.mint,
      }}
    >
      $ uvx mintfig demo
    </div>
    <div style={{ fontFamily: MONO, fontSize: 21, color: C.muted }}>
      --matrix in the CLI · mode=&quot;matrix&quot; in Python
    </div>
  </AbsoluteFill>
);

// Beats after the first fade in over 0.25 s; the loop back to beat 1 is a clean cut.
const FadeIn: React.FC<{ skip: boolean; children: React.ReactNode }> = ({ skip, children }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const op = skip ? 1 : interpolate(frame, [0, sec(fps, 0.25)], [0, 1], CLAMP);
  return <AbsoluteFill style={{ opacity: op }}>{children}</AbsoluteFill>;
};

export const MatrixShowcase: React.FC = () => {
  const { fps, width, height } = useVideoConfig();
  const k = Math.min(width / 1280, height / 720);
  const starts = BEATS.reduce<number[]>((acc, _b, i) => [...acc, i === 0 ? 0 : acc[i - 1] + sec(fps, BEATS[i - 1])], []);
  const beats = [BeatHook, BeatTwoSurfaces, BeatHeatmap, BeatMono, BeatEnd];
  return (
    <AbsoluteFill style={{ backgroundColor: C.bg }}>
      <div
        style={{
          position: "absolute",
          left: (width - 1280 * k) / 2,
          top: (height - 720 * k) / 2,
          width: 1280,
          height: 720,
          transform: `scale(${k})`,
          transformOrigin: "top left",
        }}
      >
        {beats.map((Beat, i) => (
          <Sequence key={i} from={starts[i]} durationInFrames={sec(fps, BEATS[i])} layout="none">
            <FadeIn skip={i === 0}>
              <Beat />
            </FadeIn>
          </Sequence>
        ))}
      </div>
    </AbsoluteFill>
  );
};
