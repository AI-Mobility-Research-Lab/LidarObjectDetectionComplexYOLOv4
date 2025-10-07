# Repository Guidelines

## Project Structure & Module Organization
Core example logic lives in `LidarObjectDetectionUsingComplexYOLOV4Example.m`, which orchestrates data prep, training, and evaluation. Supporting helpers such as `transformPCtoBEV.m`, `removeEmptyData.m`, and `process_all_frames.m` sit alongside the main script for quick reuse. Lightweight entry points include `minimal_inference.m` for running a pretrained detector and `downloadPretrainedComplexYOLOv4.m` for fetching weights. Place raw PandaSet samples under `data/`, download or checkpointed models under `models/`, and generated figures or logs under `results*/`. Avoid checking large datasets into version control; instead, document external paths in comments or `.gitignore`.

## Build, Test, and Development Commands
- `matlab -batch "downloadPretrainedComplexYOLOv4"` — Pull the Tiny Complex-YOLOv4 weights into `models/`.
- `matlab -batch "LidarObjectDetectionUsingComplexYOLOV4Example"` — Execute the full training/evaluation workflow using local PandaSet assets.
- `matlab -batch "minimal_inference"` — Run deterministic inference on the sample point cloud and populate `results/` with BEV plots.
When iterating on a single helper, prefer `matlab -batch "run('helperName.m')"` to keep MATLAB sessions short-lived.

## Coding Style & Naming Conventions
Follow MATLAB style guidelines: 4-space indentation, lowercase function files with camelCase names (e.g., `helperDownloadPandasetData`). Keep scripts idempotent; gate heavy operations behind flags such as `doTraining`. Document configurable paths with `fullfile` to preserve cross-platform behavior, and surface tunable parameters near the top of each script.

## Testing Guidelines
No formal unit test suite is shipped. Validate preprocessing edits by running `matlab -batch "minimal_inference"` and confirming unchanged detection counts. For training changes, compare metrics stored in `results*/trainingProgress.mat` or equivalent log artifacts. Name any new validation scripts `*_test.m` so they can be gathered with `matlab -batch "runtests('pattern')"`.

## Commit & Pull Request Guidelines
Use imperative, sentence-case commit messages similar to `Remove .DS_Store file and add it to .gitignore`. Each PR should include: a concise summary of the scenario covered, instructions for reproducing MATLAB runs (exact `matlab -batch` commands), references to tracked issues, and before/after visuals if plotting output changed. Highlight any new data dependencies or checkpoint files so reviewers can fetch them before testing.
