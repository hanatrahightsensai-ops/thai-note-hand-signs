import { copyFileSync, cpSync, mkdirSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { extname, resolve } from "node:path";
import { defineConfig } from "vite";

const projectRoot = fileURLToPath(new URL(".", import.meta.url));
const outputDir = resolve(projectRoot, "dist");

export default defineConfig({
  root: resolve(projectRoot, "web"),
  publicDir: resolve(projectRoot, "web/public"),
  build: {
    outDir: outputDir,
    emptyOutDir: true,
  },
  plugins: [{
    name: "copy-mediapipe-assets",
    configureServer(server) {
      server.middlewares.use(async (request, response, next) => {
        const match = /^\/(models|wasm)\/([a-zA-Z0-9._-]+)$/.exec(request.url ?? "");
        if (!match) return next();
        const directory = match[1] === "models"
          ? resolve(projectRoot, "model/mediapipe")
          : resolve(projectRoot, "node_modules/@mediapipe/tasks-vision/wasm");
        try {
          const contents = await readFile(resolve(directory, match[2]));
          response.setHeader("Content-Type", extname(match[2]) === ".wasm" ? "application/wasm" : "application/javascript");
          response.end(contents);
        } catch (error) {
          next(error);
        }
      });
    },
    closeBundle() {
      const modelsDir = resolve(outputDir, "models");
      mkdirSync(modelsDir, { recursive: true });
      for (const model of ["hand_landmarker.task", "pose_landmarker_full.task"]) {
        copyFileSync(resolve(projectRoot, "model/mediapipe", model), resolve(modelsDir, model));
      }
      cpSync(
        resolve(projectRoot, "node_modules/@mediapipe/tasks-vision/wasm"),
        resolve(outputDir, "wasm"),
        { recursive: true },
      );
    },
  }],
});
