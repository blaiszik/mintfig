import { Config } from "@remotion/cli/config";
import { existsSync } from "node:fs";

const systemChrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
if (existsSync(systemChrome)) {
  Config.setBrowserExecutable(systemChrome);
}
Config.setChromeMode("headless-shell");
Config.setVideoImageFormat("jpeg");
Config.setJpegQuality(94);
