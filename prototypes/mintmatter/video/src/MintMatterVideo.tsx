import React from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  Sequence,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

export const MINTMATTER_FPS = 30;
export const MINTMATTER_SECONDS = 34.0;
export const MINTMATTER_DURATION = Math.round(MINTMATTER_SECONDS * MINTMATTER_FPS);

const C = {
  bg: "#08100E",
  surface: "#0F1A17",
  borderHi: "#27473D",
  ink: "#F1F7F5",
  muted: "#8BA69D",
  mint: "#38DDA9",
};

const SANS = '-apple-system, "SF Pro Display", "Helvetica Neue", Helvetica, Arial, sans-serif';
const SERIF = 'Georgia, "Newsreader", "Iowan Old Style", serif';
const MONO = '"SF Mono", Menlo, "JetBrains Mono", Consolas, monospace';

const CLAMP = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const EASE = Easing.bezier(0.16, 1, 0.3, 1);

const sec = (t: number) => Math.round(t * MINTMATTER_FPS);

const Backdrop: React.FC = () => (
  <AbsoluteFill style={{ background: C.bg, overflow: "hidden" }}>
    <div
      style={{
        position: "absolute",
        left: 360,
        top: -260,
        width: 1200,
        height: 700,
        borderRadius: "50%",
        background: "radial-gradient(circle, rgba(56,221,169,0.09) 0%, rgba(8,16,14,0) 70%)",
      }}
    />
  </AbsoluteFill>
);

// Single clean, unhurried full-stage plate scene (minimal chrome: 1 short line + big figure)
const ShowcaseBeat: React.FC<{
  headline: string;
  src: string;
  codePill?: string;
  darkPlate?: boolean;
  durationFrames: number;
}> = ({ headline, src, codePill, darkPlate = false, durationFrames }) => {
  const frame = useCurrentFrame();

  const enterOp = interpolate(frame, [0, 20], [0, 1], { ...CLAMP, easing: EASE });
  const exitOp = interpolate(frame, [durationFrames - 18, durationFrames], [1, 0], {
    ...CLAMP,
    easing: EASE,
  });
  const op = Math.min(enterOp, exitOp);

  const headY = interpolate(frame, [0, 22], [14, 0], { ...CLAMP, easing: EASE });
  const cardY = interpolate(frame, [4, 26], [24, 0], { ...CLAMP, easing: EASE });
  const zoom = interpolate(frame, [0, durationFrames], [1.0, 1.022], CLAMP);

  return (
    <AbsoluteFill style={{ opacity: op }}>
      <Backdrop />

      {/* Minimal single-line header */}
      <div
        style={{
          position: "absolute",
          left: 88,
          right: 88,
          top: 46,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          transform: `translateY(${headY}px)`,
        }}
      >
        <div
          style={{
            fontFamily: SANS,
            fontSize: 38,
            fontWeight: 600,
            color: C.ink,
            letterSpacing: "-0.025em",
          }}
        >
          {headline}
        </div>
        {codePill ? (
          <div
            style={{
              fontFamily: MONO,
              fontSize: 20,
              fontWeight: 600,
              color: C.mint,
              background: C.surface,
              border: `1.5px solid ${C.borderHi}`,
              borderRadius: 999,
              padding: "9px 22px",
            }}
          >
            {codePill}
          </div>
        ) : null}
      </div>

      {/* Generous full-stage figure container */}
      <div
        style={{
          position: "absolute",
          left: 88,
          right: 88,
          top: 124,
          bottom: 56,
          transform: `translateY(${cardY}px)`,
          borderRadius: 18,
          overflow: "hidden",
          background: darkPlate ? "#0D1513" : "#FFFFFF",
          border: `1.5px solid ${darkPlate ? C.borderHi : "rgba(255,255,255,0.20)"}`,
          boxShadow: "0 32px 96px rgba(0,0,0,0.58)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: darkPlate ? 12 : 16,
        }}
      >
        <Img
          src={staticFile(src)}
          style={{
            maxWidth: "100%",
            maxHeight: "100%",
            objectFit: "contain",
            borderRadius: 8,
            transform: `scale(${zoom})`,
          }}
        />
      </div>
    </AbsoluteFill>
  );
};

// Beat 0: Calm Hero Opener (3.5 s)
const BeatOpener: React.FC<{ durationFrames: number }> = ({ durationFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const titleSpring = spring({ frame: frame - 8, fps, config: { damping: 20, stiffness: 95 } });
  const subOp = interpolate(frame, [24, 46], [0, 1], { ...CLAMP, easing: EASE });
  const fadeOut = interpolate(frame, [durationFrames - 18, durationFrames], [1, 0], {
    ...CLAMP,
    easing: EASE,
  });

  return (
    <AbsoluteFill style={{ opacity: fadeOut }}>
      <Backdrop />
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <div
          style={{
            fontFamily: SANS,
            fontSize: 136,
            fontWeight: 800,
            letterSpacing: "-0.045em",
            lineHeight: 1.0,
            color: C.ink,
            opacity: titleSpring,
            transform: `translateY(${(1 - titleSpring) * 28}px)`,
          }}
        >
          mint<span style={{ color: C.mint }}>matter</span>
        </div>
        <div
          style={{
            marginTop: 26,
            fontFamily: SERIF,
            fontSize: 38,
            color: "#C5D8D1",
            opacity: subOp,
            transform: `translateY(${(1 - subOp) * 14}px)`,
          }}
        >
          Publication figures for materials &amp; chemistry.
        </div>
      </div>
    </AbsoluteFill>
  );
};

// Beat 6: Quiet Closer (3.5 s)
const BeatCloser: React.FC<{ durationFrames: number }> = ({ durationFrames }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = spring({ frame: frame - 4, fps, config: { damping: 20, stiffness: 95 } });
  const subOp = interpolate(frame, [20, 40], [0, 1], { ...CLAMP, easing: EASE });

  return (
    <AbsoluteFill>
      <Backdrop />
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <div
          style={{
            fontFamily: SANS,
            fontSize: 120,
            fontWeight: 800,
            letterSpacing: "-0.045em",
            color: C.ink,
            opacity: s,
            transform: `scale(${0.97 + 0.03 * s})`,
          }}
        >
          mint<span style={{ color: C.mint }}>matter</span>
        </div>
        <div
          style={{
            marginTop: 26,
            fontFamily: MONO,
            fontSize: 22,
            color: C.muted,
            letterSpacing: "0.06em",
            opacity: subOp,
          }}
        >
          mintchip · mintfig · <span style={{ color: C.mint, fontWeight: 700 }}>mintmatter</span>
        </div>
      </div>
    </AbsoluteFill>
  );
};

// Root Composition (34.0 s = 1020 frames @ 30 fps — unhurried, human-readable pacing)
export const MintMatterVideo: React.FC = () => {
  const beats = [
    { dur: sec(3.5), el: (d: number) => <BeatOpener durationFrames={d} /> },
    {
      dur: sec(4.2),
      el: (d: number) => (
        <ShowcaseBeat
          headline="One code path, any journal style."
          codePill='journal="nature"'
          src="plates/01_nature_perovskite_4panel.png"
          durationFrames={d}
        />
      ),
    },
    {
      dur: sec(4.2),
      el: (d: number) => (
        <ShowcaseBeat
          headline="Switch publisher formatting with one argument."
          codePill='journal="jacs"'
          src="plates/02_jacs_catalysis_with_molecule.png"
          durationFrames={d}
        />
      ),
    },
    {
      dur: sec(4.8),
      el: (d: number) => (
        <ShowcaseBeat
          headline="ACS-1996 2D stereochemistry & ChimeraX 3D — pure Python."
          src="plates/05_nature_chem_iconic_molecules.png"
          durationFrames={d}
        />
      ),
    },
    {
      dur: sec(4.8),
      el: (d: number) => (
        <ShowcaseBeat
          headline="Porous frameworks paired with sorption kinetics."
          src="plates/10_nature_mof5_reticular_pore.png"
          durationFrames={d}
        />
      ),
    },
    {
      dur: sec(4.8),
      el: (d: number) => (
        <ShowcaseBeat
          headline="Structures, operando XRD & Arrhenius in one figure."
          src="plates/14_nature_energy_operando_cathode.png"
          durationFrames={d}
        />
      ),
    },
    {
      dur: sec(4.2),
      el: (d: number) => (
        <ShowcaseBeat
          headline="Instant dark mode for talks."
          codePill='style="obsidian"'
          src="plates/13_obsidian_3d_gallery_triptych.png"
          darkPlate
          durationFrames={d}
        />
      ),
    },
    {
      dur: sec(3.5),
      el: (d: number) => <BeatCloser durationFrames={d} />,
    },
  ];

  let cursor = 0;
  return (
    <AbsoluteFill style={{ background: C.bg }}>
      {beats.map((b, idx) => {
        const from = cursor;
        cursor += b.dur;
        return (
          <Sequence key={idx} from={from} durationInFrames={b.dur}>
            {b.el(b.dur)}
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
