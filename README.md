# relief-atlas

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img src="assets/logo-light.svg" width="180" alt="RELIEF-ATLAS logo: an indexed contact sheet of 3D assets over terrain contours.">
  </picture>
</p>

**A manifest-driven pipeline for disaster relief and civil-protection 3D assets.**

This repository generates reference images, textured GLB meshes, and Gaussian containers for visual simulation, research, and planning. The local backend runs Qwen-Image-2.1 and TRELLIS.2 on Apple Silicon. A separate cloud backend uses paid fal.ai and Runware APIs.

The four active relief manifests define **10,079 planned items**. Under the default text policy, **9,509 items are allowed**, 540 items are restricted, and 30 items are blocked. These counts describe planned input coverage, not a completed or certified release. A Git clone does not include generated binaries or model weights.

**On a prepared Mac offline:** go straight to [Start, pause and resume offline](#start-pause-and-resume-offline). The four double-click controls use the installed runtimes and cached models. Fresh setup and paid cloud commands later in this README are separate workflows.

| Geography | Manifest rows | Coverage |
| --- | ---: | --- |
| Germany | 4,079 | DRK, THW, Feuerwehr, Bundespolizei, Bundeswehr |
| EU | 2,500 | Civil Protection, Red Cross, member states |
| Ukraine | 2,500 | Humanitarian response, recovery, rebuilding |
| General | 1,000 | Global disaster response |

## Start without generating assets

Run these commands from the repository root. They require only the Python standard library:

```bash
# Preview a four-item selection without setup or inference
python3 scripts/local/run_all.py --dry-run --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001

# List policy classifications
python3 scripts/local/content_policy.py --list blocked
python3 scripts/local/content_policy.py --list restricted

# Count remaining work using current artifact-bound certification
python3 scripts/local/pending.py --certified --json

# Check release eligibility without writing a release manifest
python3 scripts/local/release_manifest.py --dry-run
```

A fresh checkout has no local assets or QA ledgers, so pending work is expected. A dry-run release command can succeed with zero included assets. Always read the counts in its output.

## What the local pipeline does

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/diagrams/local-pipeline-compact-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/diagrams/local-pipeline-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/local-pipeline-dark.svg">
  <img src="assets/diagrams/local-pipeline-light.svg" width="1120" alt="Local pipeline: a policy-screened saved selection feeds Qwen-Image-2.1 and image QA, then TRELLIS.2 with DINOv3 and the trained structure decoder. One decoded mesh and voxel grid produce a textured GLB mesh and a Gaussian container, each with its own QA gate. A separate audit determines release membership.">
</picture>

<a href="https://raw.githubusercontent.com/sepahead/relief-atlas/main/assets/figures/local-pipeline.png"><img src="assets/zoom.svg" alt="Zoom in" width="100" height="28"></a>

The local pipeline keeps the same item selection across generation, QA, and release. TRELLIS.2 decodes one shared mesh and voxel grid, then exports a textured GLB mesh and a Gaussian container. Arrows in the figure show data flow; generation steps run sequentially.

Every generation stage and QA stage uses the same selection and policy flags. When an item fails content QA, the pipeline retries with a new seed. After three content rejections, the pipeline quarantines the item. Missing renderers or runtime errors stop the run without deleting valid assets. A separate release command computes which deliverables qualify for release.

| Role | Model or component | Execution |
| --- | --- | --- |
| Reference image | Qwen-Image-2.1 | Pinned Diffusers runtime, PyTorch MPS |
| Opaque-image matting | BiRefNet with chroma fallback | CPU; native Qwen alpha stays intact |
| Image-to-3D | TRELLIS.2-4B through the pinned trellis-mac port | MPS and Metal texture bake |
| Image conditioning | DINOv3 ViT-L/16 | Required trained checkpoint, MPS |
| Sparse structure decoder | TRELLIS-image-large `ss_dec_conv3d_16l8_fp16` | MPS |
| Emblem and text projection | `scripts/local/emblem_project.py` (schema v4) | Offline `moderngl` in mesh runtime |
| Image safety screen | Falconsai/nsfw_image_detection | CPU; required for certified image QA |
| Compressed Gaussian container | Niantic SPZ binding | Optional; falls back to SPLAT |

Exact model revisions, required files, and checkpoint SHA256 hashes live in [config/local_models.json](config/local_models.json). Runtime pins live in [config/local_runtime.json](config/local_runtime.json), [requirements-image.txt](requirements-image.txt), and [requirements-mesh.txt](requirements-mesh.txt). The configured local image model identity is `local/qwen-image-2.1`. Historical outputs from earlier models keep their recorded provenance. Measure quality, speed, and memory use with an isolated pilot on the target Mac before starting a large run.

## Reference prompt recipes

Active generation manifests store a versioned reference recipe (`PROMPT_VERSION = 2`). Each recipe gives explicit subject, geometry, surface condition, viewpoint, capture, and background instructions.

- [generation_prompts.py](scripts/local/generation_prompts.py) compiles and adapts prompts at runtime.
- [prompt_specs.py](scripts/local/prompt_specs.py) defines standalone parts, assemblies, explicit sets, and named models.
- [shape_specs.py](scripts/local/shape_specs.py) selects conservative geometry rules from the primary object noun, not from incidental cargo or context words.

Recipes preserve authored rotor counts, motor axes, hub alignments, tent designs, requested poses, dimensions, colors, and emblems. Coaxial rotor pairs and helicopter tail rotors keep their own layouts. Standalone parts stay single components, and explicit multi-object sets stay full sets. For example, the [DJI FlyCart 30](https://www.dji.com/media-center/announcements/dji-launch-fly-cart-30) uses four coaxial rotor pairs, whereas the generic cargo octocopter records an explicit eight-boom layout based on the Freefly ALTA8 manual.

The local [reference library](config/reference_library.json) records primary sources, scope limits, and whether a visual reference was inspected. Each cited recipe binds those records by hash. A family example does not verify an exact product model, and authored primitive dimensions are not web research.

At generation time, `normalize_generation_prompt()` adapts manifest prompts without editing frozen files in `manifests/`:

- **Named agencies and units:** keep only the requested emblem and render exact uppercase lettering (including local-language capitals and diacritics) in clean, bold block letters.
- **Explicitly marked items without named text:** keep only the requested graphic symbols cleanly and leave all other panels plain.
- **Unmarked items:** keep all surfaces plain and unbranded, with no invented text, brand names, logos, labels, or stickers.
- **Road vehicles:** keep license plates blank.
- **Multi-attachment machines and portable satellite terminals:** show one primary mounted attachment without loose spare parts, and show portable satellite dishes deployed on their tripod mount instead of closed in a crate.

Original source wording stays in each row under `generation_prompt.sources` with its SHA256 hashes. Policy checks both original and rewritten wording and keeps the stricter classification. Rewriting prompts does not change item IDs, selection, physics metadata, or historical outputs. Local Qwen prompts use the native RGBA format from the [Qwen-Image-2.1 model card](https://huggingface.co/Qwen/Qwen-Image-2.1#transparent-image-generation-rgba). Cloud prompt helpers use the same recipe with a neutral background.

```bash
# Audit all source generation manifests without model loading or API calls
python3 scripts/rewrite_generation_prompts.py --report state/prompt_audit.json --review-guide state/prompt_review.json

# Write checked recipes while keeping original source text
python3 scripts/rewrite_generation_prompts.py --apply --report state/prompt_rewrite.json
```

The rewrite script checks identity preservation, policy eligibility, source hashes, distinct allowed active prompts, and idempotence before writing. `generate_prompts.py` emits the same recipes for new manifests and keeps integrated `legacy_` rows in existing destination files. Existing images, meshes, and frozen run snapshots keep their recorded prompts. Use separate output and state folders to compare a new recipe.

Prompt rules guide image generation, but automated QA cannot prove motor count, spelling accuracy, or mechanical alignment. The review guide lists each distinct visual definition, its evidence, affected manifest rows, and visual checks. Its approval fields start as `false`. Read [docs/prompt-design.md](docs/prompt-design.md) before adding references or changing type rules.

### Optional eight-boom structure guide

Text-only prompts can still drop a motor on the generic eight-boom cargo octocopter. An optional local structure guide fixes eight illustrative boom and hub positions before native Qwen image editing. It supports only that explicit flat eight-boom cargo layout:

```bash
meshmaker/local/trellis-mac/.venv/bin/python scripts/local/build_structure_guide.py \
  --id ger_uav_0001 --output state/drone_guide/layout.png

RELIEF_OUTPUT_DIR="$PWD/state/drone_guided/outputs" \
RELIEF_STATE_DIR="$PWD/state/drone_guided/state" \
meshmaker/local/imgenv/bin/python scripts/local/qwen_imagegen.py \
  --ids ger_uav_0001 --structure-reference state/drone_guide/layout.png --size 1024
```

The builder writes a transparent PNG, an illustrative GLB, and a hash-bound JSON sidecar. These files are authored guides, not generated deliverables or metric CAD models. Qwen records the edit intent and guide hashes. Always inspect the generated reference image before 3D reconstruction, because conditioning does not guarantee every motor survives. `--structure-reference` and `--reframe-reference` are mutually exclusive; each requires one explicit item ID and keeps its source files intact.

## Start, pause and resume offline

### Everyday controls

On a prepared Mac, local generation runs with no internet connection. Double-click these files in the repository folder:

| File | Action |
| --- | --- |
| [Start.command](Start.command) | Start the saved run, or freeze the configured collection on first start |
| [Pause.command](Pause.command) | Save paused intent and stop active worker processes |
| [Resume.command](Resume.command) | Continue the saved run using verified files on disk |
| [Status.command](Status.command) | Show progress and current stage without starting work |

No terminal window or virtual environment activation is needed. `Start` installs a macOS user LaunchAgent. A running job resumes automatically after reboot **when you log in**. A manual pause stays paused across logins. Closing the terminal does not stop the job.

The offline worker runs inside a macOS `sandbox-exec` profile that denies network access and sets Hugging Face offline flags. It never installs packages, downloads weights, or calls the paid cloud backend. If a prerequisite is missing, the worker stops and writes the error to status and logs.

Use **Start** for the first run and **Resume** after a pause. Repeated clicks are safe. Clicking **Resume** before the first start prepares the default run. **Status** is strictly read-only. For unattended runs, keep the Mac on AC power with the lid open. The worker blocks idle sleep while active, but lid closure, forced sleep, or shutdown can interrupt GPU work. After waking, check **Status**; **Resume** rechecks interrupted work.

### Selection and settings

On first start, the offline controller reads [config/offline_run.json](config/offline_run.json). It freezes all default-policy allowed active items into manifest snapshots under `state/offline_controller/runs/<run-id>/`.

| Offline default | Value and behavior |
| --- | --- |
| Selection | All 9,509 default-policy allowed active rows, frozen on first start |
| Scheduling order | `interleaved`: rotates proportionally across geographies and categories so partial runs cover all categories; use `--order sequential` for manifest order, while explicit `--ids` keep caller order |
| Image model | `local/qwen-image-2.1`, 40 steps, guidance 1.0, 1024 px square |
| 3D geometry | TRELLIS.2, `1024_cascade`, 2048 textures, 300,000 target faces, native sampler defaults |
| Guided cargo octocopter | Authored eight-boom guide with `1536_cascade` geometry; existing valid references stay reused |
| Gaussian container | `spz`, falling back to `splat` if the SPZ binding is unavailable |
| Low battery | Pause sampling at 15% or lower on battery; resume on AC power or above 25% charge |
| Disk reserve | Wait below 16 GB free before starting an item; this is a working floor, not the full collection budget |
| Controller retries | Up to 3 attempts per incomplete item with a 60-second wait; QA keeps its own content retry limit |

Each distinct geometry, texture, and container preset runs its own preflight check before its first pending item. Low-battery wait state survives worker restarts and manual pauses. Power, disk space, and pipeline ownership are rechecked while waiting for the GPU lease.

Finished artifacts are revalidated against their SHA256 hashes and current QA contract (`QA_VERSION = 7`). Pausing during sampling restarts that unfinished stage on resume because denoising tensors live only in memory. Committed references and completed deliverables stay intact. The controller prevents duplicate workers, serializes GPU CLI processes, and bounds retries. Completion requires positive release membership for every selected item. Quarantined or failing items stay visibly incomplete.

A saved run always keeps its frozen item set (`target_ids`), frozen manifest snapshots (`manifest_sha256`), and output/state paths. For a default-profile run (created without a custom `--profile`), `Start` and `Resume` sync non-selection generation settings (`order`, `pipeline_type`, `texture_size`, `mesh_steps`, `target_faces`, `gs_format`, `image_steps`, `image_guidance`, `image_size`, `structure_guides`, `guided_pipeline_type`, `disk_reserve_gb`) from [config/offline_run.json](config/offline_run.json). Custom-profile runs keep their original saved settings.

To change item selection or output/state folders, pause first and run `./atlas start --new-run` with the new options. Old plans and generated files remain on disk. Changing generation settings does not regenerate already certified assets. Use a separate output/state folder pair for a controlled settings comparison.

### Recovery after an interruption

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/diagrams/offline-recovery-compact-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/diagrams/offline-recovery-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/offline-recovery-dark.svg">
  <img src="assets/diagrams/offline-recovery-light.svg" width="1120" loading="lazy" alt="Offline recovery: saved intent controls the worker. Pause saves intent before stopping child processes; Status is read-only. Resume checks the saved plan, file hashes, and current QA, then generates a missing reference, rebuilds incomplete 3D from a committed image, runs missing QA on complete exports, or audits final release membership. A crashed worker restarts in a logged-in session when intent is running; reboot recovery requires login.">
</picture>

<a href="https://raw.githubusercontent.com/sepahead/relief-atlas/main/assets/figures/offline-recovery.png"><img src="assets/zoom.svg" alt="Zoom in" width="100" height="28"></a>

You can pause between any stages, including after a reference image commits and before 3D generation finishes. Resume checks files and commit metadata on disk instead of trusting old progress messages:

| Saved files before interruption | What Resume does |
| --- | --- |
| Nothing, raw frame only, or hidden temporary files | Generate the reference image; temporary files never count as commits |
| PNG without matching `image_meta.json` | Regenerate the uncommitted reference; native edits require matching saved edit intent |
| Committed PNG without a GLB mesh | Keep the image, finish image QA if needed, then generate the 3D deliverable |
| GLB mesh without a Gaussian container, or geometry without `metadata.json` | Keep the committed image and regenerate the complete 3D stage (GLB mesh and Gaussian container) |
| Complete 3D deliverable with missing or stale QA | Reuse the 3D files and run required QA; content rejections follow bounded retries and quarantine |
| 3D geometry bound to an older PNG hash | Keep the current committed reference and regenerate 3D geometry from it |
| All stages certified, but release accounting interrupted | Recheck certification and write the release manifest without loading generation models |

After a crash or power loss, the LaunchAgent runs the same recovery when you log in. Pause saves paused intent before stopping child processes. Repeated Start or Resume clicks keep the saved selection and never start a second worker. Earlier completed items remain intact when a later item stops.

By default, assets save to `outputs_relief/<geography>/<category>/<id>/`, controller state saves to `state/offline_controller/`, and QA ledgers save to `state/qa_*.json`. Keep these folders in place. Hashing large output trees can take time; Status reports scanning separately from generation.

Keep this repository at the same filesystem path on your Mac. Saved plans, the LaunchAgent, and Python environments use absolute paths. Preserve `meshmaker/local/` (models, upstream source, and virtual environments), the managed Python installations used by those environments, and your output and state folders. Keep external drives mounted. A fresh Git clone cannot replace these prepared files while offline.

### Terminal commands and bounded runs

Run the same offline controls from the repository root:

```bash
./atlas start
./atlas pause
./atlas resume
./atlas status
./atlas logs
./atlas plan                 # preview selection without starting models or installing launchd
```

Finder `.command` files locate the repository root automatically. `start` and `resume` return once the background service launches; `status` shows live progress. `pause` writes paused intent first and waits for owned child processes to exit. If shutdown takes time, run `./atlas status` again. A later `resume` replaces the pause.

To run a bounded pilot in separate output and state folders:

```bash
# Preview the selection without creating a saved run
./atlas plan --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001

# Start a bounded run (if a run already exists, pause first and add --new-run)
./atlas start --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001 \
  --output-dir outputs_offline_pilot --state-dir state/offline_pilot
```

The four Finder controls operate on that saved pilot until you start a new run. To return to the full default collection, pause and run `./atlas start --new-run`. The controller never moves files automatically between pilot and production folders.

To manage an isolated secondary controller, place `--control-dir /absolute/path` before the subcommand on **every** call. The Finder `.command` files always target the default `state/offline_controller/`.

### Offline readiness check with network denied

`Start` runs preflight automatically. To test cached models, Python imports, MPS allocation, and disk capacity yourself offline without sampling:

```bash
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  meshmaker/local/imgenv/bin/python scripts/local/preflight.py --phase all \
  --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001 --texture-size 2048
```

To test the guided cargo-octocopter preset (`1536_cascade`):

```bash
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  meshmaker/local/imgenv/bin/python scripts/local/preflight.py --phase all \
  --ids ger_uav_0001 --pipeline-type 1536_cascade --texture-size 2048
```

These commands use existing local files and Python environments only. They do not download models or install launchd jobs. Passing preflight verifies local prerequisites; generation and QA still run per pending item.

Cached local runs need no Hugging Face login, API keys, or internet access. Missing or damaged weights require a healthy local backup or online preparation; `Resume` never downloads replacements. Do not run `setup_local.sh`, package upgrades, or checkpoint download commands during normal offline work.

### Status meanings and troubleshooting

| Status | Meaning and next action |
| --- | --- |
| Not started | Run Start when ready to begin |
| Scanning / verifying | Controller is checking file hashes and QA ledgers; wait for scan to finish |
| Preflight / structure guide / generating | Active work; check Status for current item and stage |
| Item checked / release | Moving to next item or writing the final release manifest |
| Paused | Manual pause is saved; run Resume to continue |
| Waiting for power | Connect AC power or charge above 25%; manual Pause still overrides |
| Waiting for disk | Free disk space on the output volume; worker rechecks automatically |
| Waiting for GPU / pipeline | Another local job holds the GPU lease or lock; wait for it to exit or pause it |
| Retry wait | A bounded item attempt failed; read logs or wait for the next attempt |
| Recovering / interrupted | Supervisor is reconciling saved state; if this persists, run Resume and read logs |
| Needs attention | Prerequisite error, changed snapshot, exhausted retries, or quarantine; inspect saved error and logs |
| Completed | Every saved target has current required QA and belongs to the saved release manifest |

If Status reports **needs attention**, run `./atlas logs` and inspect the saved error. After fixing a local runtime or disk problem, run **Resume**. QA quarantine stays recorded for review. The controller reports **Completed** only when every selected item passes all required gates and enters the release manifest.

`./atlas logs` prints both recent stage logs and `supervisor.log`. Key local files:

| Path | Purpose |
| --- | --- |
| `state/offline_controller/control.json` | Latest intent and committed run ID |
| `state/offline_controller/status.json`, `phase.json` | Counts, heartbeat, active item and stage, and error details |
| `state/offline_controller/supervisor.log` | Background-service startup output |
| `state/offline_controller/runs/<run-id>/plan.json` | Frozen selection, settings, and absolute output/state paths |
| `state/offline_controller/runs/<run-id>/manifests/` | Hash-bound selected manifest snapshots |
| `state/offline_controller/runs/<run-id>/run.log` | Full stage output |
| `state/offline_controller/runs/<run-id>/progress.json` | Controller retry tracking |
| `state/offline_controller/runs/<run-id>/guides/` | Cached authored geometry guides and provenance |
| `state/offline_controller/runs/<run-id>/release_manifest.json` | Positive release membership and file hashes |
| `<saved-state-dir>/preflight.json` | Latest worker prerequisite report |
| `<saved-state-dir>/qa_{images,meshes,gaussians}.json` | Current artifact-bound QA ledgers |
| `<saved-state-dir>/qa_quarantine.json` | Items held for content review |

Do not rename files or delete lock files to repair a run. macOS releases file locks after a process exits even if a PID file stays on disk. Keep snapshots, commit metadata, quarantine records, and QA ledgers intact. Restore damaged state from a known backup. The controller stops on unreadable or modified state instead of assuming items passed. A missing renderer or safety model requires restoring the runtime; bypassing QA never produces a certified release.

To remove automatic login recovery, run `./atlas uninstall`. This pauses the job and removes only this controller's user LaunchAgent while keeping saved plans, assets, and QA ledgers. The next Start or Resume reinstalls the service. The workspace model-preparation service described later is separate from these controls.

See [docs/offline-run.md](docs/offline-run.md) for full offline recovery details.

## Prepare a fresh Apple Silicon machine

The local backend targets macOS on Apple Silicon. It was developed on an M4 Max with 128 GB unified memory. That hardware is a development reference, not a verified minimum requirement. Fresh setup requires `python3`, `uv`, `git`, and native build tools for Metal extensions. Setup creates separate Python 3.12 (image) and Python 3.11 (mesh) environments.

Request access to the configured DINOv3 model through its Hugging Face model card, then sign in with an approved Hugging Face account. Follow each model's access and license terms. Qwen-Image-2.1 downloads from its pinned public repository.

```bash
# DINOv3 model card: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
uvx --from huggingface-hub hf auth login

# Install environments, clone pinned upstream source, build extensions, and fetch weights
bash scripts/local/setup_local.sh
```

Setup reuses healthy existing environments and validates model bundles. When `aria2c` is installed, large Qwen and DINOv3 checkpoints use the resumable single-file, single-connection transfer path at the portable **256 KiB/s** default cap, saving `.aria2` resume maps every 10 seconds with slow retries. (For the current workspace's unlimited-speed Qwen policy, see [Download recovery and this workspace's service](#download-recovery-and-this-workspaces-service).) Without `aria2c`, setup falls back to the standard Hugging Face downloader without that rate cap. Package installation and Git cloning follow their own network settings. On restricted networks, install `aria2c` and review `scripts/local/setup_local.sh` before running setup.

Prepared generation and QA run offline from local files. Fetching missing weights or using the cloud backend requires network access. Local model validation and SPZ color repair work offline. Model checksum verification alone does not prove that full GPU inference succeeds.

## Run a bounded pilot first

Use separate output and state folders so pilot artifacts and QA ledgers stay separate from production. Run these commands in one shell:

```bash
export RELIEF_OUTPUT_DIR="$PWD/outputs_pilot"
export RELIEF_STATE_DIR="$PWD/state/pilot_manual"

# Check models, imports, MPS allocation, selection, and disk budget
python3 scripts/local/run_all.py --preflight-only --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001

# Generate four representative items: rubble, drone, medical tent, and vehicle
python3 scripts/local/run_all.py --batch-size 4 --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001

python3 scripts/local/verify_local.py
python3 scripts/local/release_manifest.py --dry-run
```

Inspect every reference image and QA turntable montage. Check overall shape, materials, emblems, lettering, disconnected parts, and thin components. Automated QA does not replace human review. Because `release_manifest.py` scans all manifests, items outside the four-item pilot show as missing or excluded.

QA mesh sheets show silhouette and depth views. For visual review of full exported textures, render ten-view textured and clay sheets using `moderngl` in the mesh environment:

```bash
meshmaker/local/trellis-mac/.venv/bin/python scripts/local/review_assets.py \
  "$RELIEF_OUTPUT_DIR/eu/red_cross_eu/eu_rc_0001/eu_rc_0001.glb" \
  --output "$RELIEF_STATE_DIR/visual_review"
```

`review_assets.py` writes textured sheets, clay sheets, and GLB SHA256 hashes. These diffuse-lit previews do not render full metallic/roughness PBR shading and do not grant QA passes. Compare them with the reference image and inspect rear, side, and top faces before approving a preset.

### CLI generation defaults and options

`run_all.py`, `qwen_imagegen.py`, and `trellis_meshgen.py` share these defaults:

- **Reference image:** 40 Qwen steps, guidance 1.0, 1024 px square (`--image-size 1024`).
- **3D reconstruction:** `1024_cascade` geometry, 2048 textures, 300,000 target faces, native sampler defaults, `spz` Gaussian container.
- **Scheduling:** `--order interleaved` (rotates proportionally across geographies and categories; use `--order sequential` for manifest order; explicit `--ids` always keep caller order). When `--limit N` is combined with `--order interleaved`, permitted items are selected ahead of refused policy rows while full runs keep refused rows for policy accounting.

Supported `--pipeline-type` values are `512`, `1024`, `1024_cascade`, and `1536_cascade`. Supported `--texture-size` values are `512`, `1024`, `2048`, and `4096`. Passing `--mesh-steps N` overrides the structure, shape, and texture sampler steps together; omitting it keeps pinned model defaults. `--target-faces` sets the pre-bake triangle target. Effective sampler settings and face targets are saved in `metadata.json`. Higher settings use more memory and time and require visual comparison; higher resolution alone does not guarantee better geometry. `--batch-size` limits items per pass and does not run parallel GPU inference.

Test every geometry preset with a pilot on the target machine. Allocation, renderer, and transport errors stop the run while preserving completed assets and failure records.

### Native reference reframing

If a good reference image crops an outer part, reframe it with native Qwen image editing into a separate output folder. The original PNG and matching `image_meta.json` are required and remain untouched. Reframing requires one explicit item ID and records source hashes, edit prompt, and output size:

```bash
export RELIEF_OUTPUT_DIR="$PWD/outputs_reframed"
export RELIEF_STATE_DIR="$PWD/state/reframe_manual"

meshmaker/local/imgenv/bin/python scripts/local/qwen_imagegen.py \
  --ids ger_uav_0001 \
  --reframe-reference /path/to/original/ger_uav_0001/ger_uav_0001.png \
  --width 1536 --height 1024

meshmaker/local/imgenv/bin/python scripts/local/qa.py \
  --mode images --ids ger_uav_0001 --no-wipe
```

Inspect the reframed image before running `python3 scripts/local/run_all.py --phase meshes --ids ger_uav_0001` in the same shell. Editing can alter fine details and does not guarantee complete thin 3D parts. An existing unrelated reference is refused; matching saved edits can resume. Override-policy sources cannot become default-policy outputs. Direct `qwen_imagegen.py` accepts `--width` and `--height`; `run_all.py --image-size` requests a square reference.

### Direct terminal production runs

After reviewing a pilot, run direct CLI production in the default output and state folders (or use the managed [offline controller](#start-pause-and-resume-offline)):

```bash
# Return to default output and state folders
unset RELIEF_OUTPUT_DIR RELIEF_STATE_DIR

python3 scripts/local/run_all.py --preflight-only
python3 scripts/local/run_all.py --batch-size 32

# Optional unattended shell loop after reviewing selection and disk budget
mkdir -p state
nohup bash scripts/local/run_forever.sh > state/full_run.log 2>&1 &
```

`run_forever.sh` requires `--phase all` and every QA gate, stops after repeated passes with no progress, and exits nonzero if quarantined items remain. Reruns reuse current hash-bound QA passes. Changing settings does not regenerate certified items; use a new output/state folder pair for comparisons.

## Outputs, QA and release

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/diagrams/artifact-evidence-compact-dark.svg">
  <source media="(max-width: 640px)" srcset="assets/diagrams/artifact-evidence-compact-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/artifact-evidence-dark.svg">
  <img src="assets/diagrams/artifact-evidence-light.svg" width="1120" loading="lazy" alt="Three separate claims: committed PNG and 3D files carry matching model and source-image hashes; current image, mesh, and Gaussian QA bind inspected file hashes; a separate release audit checks default policy eligibility, no overrides or quarantine, complete deliverables, and all current QA passes. Visual fidelity and physics suitability require separate human review.">
</picture>

<a href="https://raw.githubusercontent.com/sepahead/relief-atlas/main/assets/figures/artifact-evidence.png"><img src="assets/zoom.svg" alt="Zoom in" width="100" height="28"></a>

Committed files, current QA certification, and release membership are separate claims. The release manifest records positive local membership; publishing files is a separate owner action. Visual quality and physical suitability require separate human review.

Each generated item is stored at `<output>/<geography>/<category>/<item_id>/`:

| File | Meaning |
| --- | --- |
| `<id>.png` | RGBA reference image |
| `image_meta.json` | Reference model identity, prompt, seed, settings, and PNG SHA256 hash |
| `<id>.glb` | Textured polygonal GLB mesh (glTF 2.0) |
| `<id>.spz` or `<id>.splat` | Gaussian container synthesized from the decoded voxel grid |
| `metadata.json` | Source PNG hash, geometry settings, emblem-projection provenance, runtime/model versions, and timings |
| `<id>.qa_mesh_views.png`, `<id>.qa_views.png` | Ten-view mesh and Gaussian QA contact sheets |

### Coordinate systems and emblem projection

The GLB mesh and Gaussian container come from the same TRELLIS.2 decode. Gaussian output is not an independently trained multi-view reconstruction. `--gs-format both` keeps both SPZ and SPLAT; if the SPZ binding is unavailable, export uses SPLAT. GLB uses Y-up coordinates and Gaussian containers use native Z-up coordinates. Position mapping from Gaussian space to GLB is `[x, y, z] → [x, z, -y]`; orientations must transform consistently.

After texture baking, `scripts/local/emblem_project.py` (schema v4) checks the reference PNG for crisp high-contrast emblems, badges, or lettering. When detected with an unambiguous camera fit, it projects reference pixels onto visible mesh faces and matching Gaussians, verifies positive decal visibility and zero bleed across five rendered views, and promotes the updated GLB and Gaussian files atomically. When no emblem or clean camera pose exists, this stage is a byte-identical no-op.

### QA contract v7

| Gate | Checks |
| --- | --- |
| Image | Alpha coverage, 0.5% clearance from every frame edge, fragmentation, sharpness, duplicate cues, fail-closed NSFW safety screen |
| Mesh | GLB loadability and glTF 2.0 4-byte binary alignment, bounds, degenerate triangles, backdrop/slab checks, reference-relative void-black texture check, ten-view welded-mesh silhouettes, multiview-verified emblem projection provenance when applied |
| Gaussian | Primitive attributes, container count match against `metadata.json`, verified SPZ SH-DC color encoding, ten-view opaque coverage, solidity, holes, and view consistency |

QA contract v7 (`QA_VERSION = 7`) binds every pass to actual file SHA256 hashes. Older verdicts require revalidation. Geometry must match its source PNG hash, and `image_meta.json` must record the configured Qwen model and PNG hash.

NSFW screening fails closed. `--no-nsfw` or skipped QA gates produce uncertified outputs. `--no-wipe` records failures without deleting assets or charging retry attempts. Renderer and infrastructure errors stop the run without deleting valid assets. Normal content defects remove rejected artifacts before bounded retries and quarantine.

### SPZ color encoding and legacy repair

SPZ stores color as spherical-harmonics DC coefficients; SPLAT stores display RGB. The current SPZ writer and QA reader follow the [pinned Niantic SPZ format](https://github.com/nianticlabs/spz/blob/affd0ecea7fbb4c265ee119475af7ee5b2997482/src/cc/splat-types.h#L322-L328). New `metadata.json` files record `gs_color_encodings`. QA v6 and newer refuse to certify older local SPZ files with unverified color encoding while keeping their files and retry budgets intact. An earlier local writer stored raw RGB in the SPZ DC field, and its paired reader hid that bug.

To repair an export **confirmed to come from that defective local writer**, convert an isolated copy and rerun all three QA gates on the copy:

```bash
meshmaker/local/trellis-mac/.venv/bin/python scripts/local/repair_spz_colors.py \
  /path/to/original/item/item.spz --output /path/to/repaired/item \
  --confirm-legacy-rgb
```

This tool leaves the source untouched, copies the full item, converts only SPZ DC colors, verifies native decoding, and writes repair hashes into `metadata.json`. Original quantization, model identity, and source-image hashes stay intact. Untagged SPZ files cannot prove this error by themselves; do not convert cloud assets or unknown files by filename alone. Repair does not prove visual acceptance or restore missing geometry.

### Certification, release manifest, and QA pruning

Release membership requires complete deliverables, current v7 passes at all three QA gates, default policy eligibility, and no recorded override or quarantine. Files present in an output folder are not automatically included in a release.

```bash
python3 scripts/local/pending.py --certified --json
python3 scripts/local/verify_local.py
python3 scripts/local/release_manifest.py --dry-run --verbose
python3 scripts/local/release_manifest.py
```

The last command writes `state/release_manifest.json` with included IDs and file hashes; it does not upload or publish files. `--allow-missing-gs-qa` explicitly relaxes the Gaussian gate and produces an uncertified release record. QA pruning also defaults to report-only mode:

```bash
meshmaker/local/imgenv/bin/python scripts/local/qa.py --mode prune
# Add --apply only when intentionally pruning stale ledgers and retry state
```

Generated assets are visual approximations. Metric scale, collision geometry, mechanical tolerances, and mass properties require separate calibration before physics simulation or operational use.

## Storage and time

Plan disk space separately for model weights, Python environments, outputs, and scratch space:

| Component | Planning estimate |
| --- | --- |
| Qwen-Image-2.1 weights | 33.1 GB across 7 checkpoint files |
| All required local model weights | ~52.6 GB |
| Fresh weights plus environments | ~55–60 GB (builds and caches add space) |
| 9,509 `512` GLB + SPZ + reference deliverables | ~165 GB (based on 9 earlier local samples) |
| 9,509 `512` deliverables keeping both SPZ and SPLAT | ~625 GB (same sample basis) |
| Preflight compact formula: `512` geometry / `1024` textures / SPZ | ~233 GB for 9,509 pending outputs, headroom, and scratch |
| Preflight compact formula: `1024_cascade` geometry / `2048` textures / SPZ | ~546 GB for 9,509 pending outputs (~370 GB extrapolated from observed ~38.8 MB/item samples) |

Values in GB are decimal; downloader GiB and MiB are binary. Model weights sit outside the output budget. Earlier collections, optional models, caches, and backups add storage. Preflight scales its estimate with pending item count, active container format, geometry preset, and texture size; use the preflight report for each run.

The offline controller checks one item's budget at a time so it can start without reserving full-collection capacity upfront. Its 16 GB disk reserve is a safety floor, not a smaller total budget: when free space drops below 16 GB, the worker waits, keeps saved files intact, and resumes after space is freed.

Measure reference and 3D timings separately from each pilot's `image_meta.json` and `metadata.json`. Model loading, reference edits, resolution, content retries, and QA add wall-clock time. A small pilot does not prove a production ETA, and live transfer rates on unstable links do not give reliable download ETAs.

## Download recovery and this workspace's service

On a prepared image environment, download or validate Qwen checkpoints with:

```bash
# Workspace transfer policy: one file, one connection, unlimited speed, slow retries
meshmaker/local/imgenv/bin/python scripts/local/prepare_models.py --only qwen --resumable-qwen --unlimited-qwen --fingerprint

# Validate existing local bundles without network access
meshmaker/local/imgenv/bin/python scripts/local/prepare_models.py --offline
```

Passing `--unlimited-qwen` follows this workspace's current transfer policy: **one file, one connection, unlimited speed, and slow retries**. Omitting `--unlimited-qwen` restores the portable `aria2c` default cap of **256 KiB/s**.

Keep partial `.download` files and `.aria2` resume maps together. Partial filenames bind to checkpoint hashes so refreshed signed URLs reuse existing bytes. Completed Qwen files are SHA256-verified before reuse or promotion. Power loss may require retransferring recent chunks. Interrupted GPU work restarts the current item instead of resuming mid-step.

`scripts/local/resume_preparation.py` is **workspace-specific**. It depends on ignored local scripts (`state/prepare_qwen_and_pilot.py` and `state/qwen_migration/monitor_health.py`) that fresh setup does not create. On this workspace, it resumes checkpoint preparation and an isolated four-item pilot, not the full dataset:

```bash
python3 scripts/local/resume_preparation.py --status
python3 scripts/local/resume_preparation.py
# Register user LaunchAgents for reboot-and-login recovery
python3 scripts/local/resume_preparation.py --install-login
```

Running `resume_preparation.py` without `--status` restarts its services and re-enables disabled jobs. `--status` is read-only. To stop that preparation service and keep it disabled across logins:

```bash
launchctl bootout "gui/$(id -u)/org.reliefatlas.qwen-preparation"
launchctl disable "gui/$(id -u)/org.reliefatlas.qwen-preparation"
```

Keep saved partial files so the helper can resume later. Compare timestamps, logs, and launchd state instead of relying only on a heartbeat or percentage. Live progress lives in `state/`; this README does not claim that any download, pilot, or production run is complete.

## Content policy

### Earlier collections planned for integration

The Bundeswehr and other earlier collections under `legacy_original/` are valuable source assets intended for integration into the broader atlas. Their directory names show history, not disposal. Preserve their original IDs, binaries, metadata, generator identity, and license records. The three earlier defense manifests (`mesh_manifest_*.json`, 90 rows total) and `legacy_original_scripts/` record those source definitions and earlier scripts.

The active local orchestrator reads only the four `relief_manifest_*.json` files. Germany already includes 79 `legacy_` subject definitions inside its 4,079 rows. Those rows let the pipeline generate those subjects, but they do not import or certify earlier binaries. Full integration requires an explicit import mapping, provenance records, visual review, and a defined release scope. Copying or renaming folders alone does not satisfy those contracts.

Some Bundeswehr subjects fall outside the default humanitarian release policy. Planned inclusion in the broader collection and eligibility for the default release are separate decisions. Earlier cloud outputs must keep their original model identity and never be relabeled as Qwen output.

### Default text classification

The repository text classifier runs before generation and is separate from image safety screening and 3D QA:

| Tier | Current rows | Default behavior |
| --- | ---: | --- |
| `allowed` | 9,509 | Eligible by default |
| `restricted` | 540 | Excluded unless `--allow-restricted` is passed |
| `blocked` | 30 | Excluded unless `--allow-blocked` is passed |

Weapon terms match first, humanitarian exemptions match second, and military platforms or personnel match last. This classifier is a rule-based repository policy, not a guarantee of perfection. Audit matches whenever manifests or rules change. Overrides are stamped in metadata and `state/content_policy_overrides.json` and excluded from default releases. Never use overrides to make a failed release check pass.

```bash
python3 scripts/local/content_policy.py --report
python3 scripts/local/content_policy.py --list restricted --prompts
python3 scripts/local/content_policy.py --check "Pearson mine roller"
python3 scripts/local/content_policy.py --selftest
```

`--report` writes `state/content_policy_report.json`. The local orchestrator, individual phase scripts, and cloud generator share the same policy flags.

## Cloud backend

The cloud scripts call paid provider APIs and track local budgets. They are separate from local QA certification. Configured cloud model IDs live in [scripts/generate_relief.py](scripts/generate_relief.py). Verify provider availability and pricing before starting a paid run.

```bash
python3 -m venv .venv-cloud
.venv-cloud/bin/python -m pip install -r requirements.txt
cp config/api_keys.example.txt config/api_keys.txt
# Edit the ignored config/api_keys.txt file with provider keys and budgets
.venv-cloud/bin/python scripts/generate_relief.py --dry-run --provider fal --workers-per-key 1
.venv-cloud/bin/python scripts/verify_outputs.py
```

Cloud `--dry-run` requires configured active keys and may update local queue and budget state without running generation. Remove `--dry-run` only for an authorized paid run. The default is 15 workers per key; set `--workers-per-key` explicitly on limited connections. A cloud GLB count is not local release certification.

## Develop and validate

Run the unit test suite in an isolated lightweight environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-local.txt
.venv/bin/python -m unittest discover -s tests
```

Unit tests need no model weights. Some tests skip when optional dependencies are absent; always read the test summary. For runtime-sensitive changes, run the suite in both prepared local environments (`meshmaker/local/imgenv/bin/python` and `meshmaker/local/trellis-mac/.venv/bin/python`). Passing unit tests do not prove GPU inference or pilot quality.

The three [README SVG diagrams](assets/diagrams/) ship in light, dark, wide, and compact variants rendered by [scripts/render_readme_diagrams.py](scripts/render_readme_diagrams.py). Read [docs/readme-diagrams.md](docs/readme-diagrams.md) before editing them:

```bash
python3 scripts/render_readme_diagrams.py          # render all 12 SVGs
python3 scripts/render_readme_diagrams.py --check  # read-only check
```

[tests/test_resume_recovery.py](tests/test_resume_recovery.py) tests interrupted image sampling, file promotion, 3D exports, and QA commits using fake models. [tests/test_offline_run.py](tests/test_offline_run.py) tests real process termination, multi-item recovery, release recovery, and a temporary macOS LaunchAgent. Neither test module uses model weights, downloads, or paid APIs.

| Path | Responsibility |
| --- | --- |
| `manifests/relief_manifest_*.json` | Active relief item definitions (10,079 rows) |
| `scripts/local/` | Local pipeline, emblem projection, QA, policy, setup, and release |
| `scripts/generate_relief.py`, `scripts/verify_outputs.py` | Paid cloud workflow |
| `config/`, `requirements-*.txt` | Model pins, runtime pins, offline defaults, and API key template |
| `tests/` | Policy, pipeline, QA gate, recovery, and readiness tests |
| `outputs_relief/`, `state/` | Ignored generated binaries and machine-specific state (57 tracked earlier metadata records in `outputs_relief/`) |
| `meshmaker/local/` | Ignored weights, Python environments, and upstream checkout |
| `legacy_original/` | Earlier source collections (including Bundeswehr) planned for integration (68 tracked metadata records; binaries excluded) |
| `legacy_original_scripts/` | Earlier generation scripts kept for reference |

Keep output binaries, model weights, API keys, and transient logs out of Git. Read [AGENTS.md](AGENTS.md) for the shared contributor contract and [CLAUDE.md](CLAUDE.md) for Claude-specific orientation. [agent-index.json](agent-index.json) lists entry documents and validation gates; run `python3 scripts/check_agent_index.py` before pushing.

## License and citation

Repository code uses the [MIT License](LICENSE). Model weights, upstream packages, cloud providers, and generated outputs carry separate license terms. Review the pinned model licenses and provenance before distributing assets.

Citation metadata lives in [CITATION.cff](CITATION.cff). Its dataset title and abstract describe project scope; read a release manifest for actual included assets.

```bibtex
@dataset{relief_atlas_2026,
  author    = {Mahmoudian, Sepehr},
  title     = {relief-atlas: 10K+ 3D Mesh Assets for Disaster Relief and Civil Protection},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/sepahead/relief-atlas}
}
```

Related project: [cobot-atlas](https://github.com/sepahead/cobot-atlas).
