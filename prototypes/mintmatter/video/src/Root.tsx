import React from "react";
import { Composition } from "remotion";
import {
  MINTMATTER_DURATION,
  MINTMATTER_FPS,
  MintMatterVideo,
} from "./MintMatterVideo";

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="MintMatterShowcase"
        component={MintMatterVideo}
        durationInFrames={MINTMATTER_DURATION}
        fps={MINTMATTER_FPS}
        width={1920}
        height={1080}
      />
    </>
  );
};
