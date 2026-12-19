# Offline operation and recovery

Double-click **Start.command** once to begin. Use **Pause.command** to stop GPU work. Use **Resume.command** to continue. **Status.command** only reports the saved run. These files work from Finder and from any terminal directory. They do not activate Python environments.

The [README offline handoff](../README.md#start-pause-and-resume-offline) includes the complete status table, terminal examples, a network-denied readiness check, storage guidance, and local troubleshooting paths.

Start uses the whole currently eligible active collection by default. The default policy still excludes restricted and blocked rows. Original source collections, binaries, and metadata stay in the repository. This controller does not change their eligibility or import status.

## What a pause preserves

Pause first saves your intent to disk. It then stops only this job's process group. It waits for child processes to exit and escalates unresponsive children in that owned group. Model CLI processes also share a GPU lease. A second local model run cannot start while the managed job holds the lease.

References, meshes, Gaussian containers, and QA use the existing atomic commit markers and artifact hashes. Resume rescans those artifacts. A stale PID or an old percentage is not proof of completion. Resume keeps valid finished stages and restarts an interrupted current stage. Intermediate denoising tensors live in RAM and are not a resumable checkpoint.

A committed reference can resume independently of its geometry. If the image and its hash-bound `image_meta.json` exist but the GLB mesh is missing, the image generator does no inference. Resume completes image QA if necessary, then TRELLIS generates the GLB mesh and Gaussian container. If only a GLB mesh exists, or the Gaussian container or final `metadata.json` is missing, the 3D stage runs again from the saved reference. Decoded voxel data stays in RAM, so that stage regenerates both exports. Resume inspects fully committed geometry with missing or outdated QA without reloading the geometry model. Content rejections may require regeneration.

Hidden temporary files and raw frames do not count as commits. Resume regenerates a PNG if its image metadata is missing or does not match. It regenerates geometry bound to another PNG from the current reference. Interrupted native edits can recover with stale sidecars only when their durable intent matches the same source image and metadata hashes. Unrelated references stay protected.

Completed earlier items stay intact when a later item stops. An interruption during final release accounting reuses the certified assets and recreates the release manifest. Completion still requires every saved target to be included.

Start also installs a user LaunchAgent. A running job returns after reboot and login. It can continue with the terminal closed. A manual pause survives reboot and login. The supervisor cleans up the job's child processes after a crash. The next worker revalidates the on-disk state before continuing. No service runs before user login.

## Offline execution

The macOS worker and its descendants run under `sandbox-exec` with network operations denied. At startup the worker verifies that socket use is denied. It uses a loopback bind that sends no packets. Hugging Face offline and telemetry settings are also explicit. The controller never invokes setup, pip, checkpoint preparation, or the paid backend.

The existing image and mesh environments and cached checkpoints must be ready. Preflight checks them in the actual worker environment. A missing model or broken runtime produces **needs attention**, with a local report and log path. The worker does not fetch a replacement model or install dependencies.

## Saved run

The first Start freezes selected manifest rows and generation settings. It writes the snapshot before committing the plan, with source and snapshot hashes. Every generation and QA subprocess receives the same snapshot directory. Catalog or configuration edits cannot silently broaden that run.

| Location | Purpose |
| --- | --- |
| `config/offline_run.json` | Defaults for the next new run |
| `state/offline_controller/plan.json` | Convenient copy of the latest prepared plan |
| `state/offline_controller/control.json` | Your latest start/pause/resume intent and committed run ID |
| `state/offline_controller/status.json` | Worker progress, counts, and diagnostics |
| `state/offline_controller/phase.json` | Current generator or QA phase |
| `state/offline_controller/supervisor.log` | Service startup output, also shown by `atlas logs` |
| `state/offline_controller/runs/<run-id>/manifests/` | Hash-bound selected manifest snapshots |
| `state/offline_controller/runs/<run-id>/run.log` | Detailed run output |
| `state/offline_controller/runs/<run-id>/progress.json` | Bounded retry state |
| `state/offline_controller/runs/<run-id>/release_manifest.json` | Positive release membership after successful completion |
| `outputs_relief/`, `state/qa_*.json` | Default artifacts and existing certification ledgers |

The output and QA-state paths are configurable and saved in the plan. Existing valid work in those paths is reused. The controller does not automatically move or mix isolated pilot directories. To continue one of those, select its exact output/state pair in a new run.

The committed run ID selects its immutable `runs/<run-id>/plan.json`. A power cut during preparation of a replacement plan cannot change the active selection.

```bash
# Preview without starting anything
./atlas plan

# A new, bounded pilot; existing output folders are preserved
./atlas start --ids gen_dis_0001 ger_uav_0001 gen_med_0001 eu_rc_0001 \
  --output-dir outputs_offline_pilot --state-dir state/offline_pilot

# Later, any number of times
./atlas pause
./atlas resume
./atlas status
./atlas logs
```

If a plan already exists, Start and Resume preserve its frozen item selection, manifest snapshots, and output/state paths. They sync non-selection default generation settings from `config/offline_run.json` unless the run was prepared with a custom `--profile`. To change item selection or output/state directories, pause first and use `./atlas start --new-run` with the desired options. Old plans and all generated assets remain on disk. Changing settings does not force already certified assets to regenerate. Choose a separate output/state pair for a controlled comparison.

## Automatic waiting and failures

- On battery at or below 15%, the worker stops active sampling and waits. It resumes after AC power returns or the battery exceeds 25%. The thresholds are configurable. The worker saves this waiting state before child cleanup. It survives worker restart and manual pause. A manual pause takes precedence over recovery.
- Below the configured disk reserve (default 16 GB free), the worker waits without deleting existing files. It resumes after enough space becomes available.
- The worker waits when another pipeline owns the same QA-state lock or GPU lease. It rechecks power, disk space, and pipeline ownership during the GPU wait.
- An incomplete item gets a bounded number of attempts with a delay. Other pending items can still finish. Content quarantine stays in the QA ledger.
- The controller reports repeated failures, missing prerequisites, changed snapshots, or quarantine as **needs attention**. It never reports them as completed. Resume rechecks the environment and can retry controller failures. It does not erase QA quarantine.

The standard preset processes one item at a time on the GPU in **category-interleaved order** (`"order": "interleaved"`). It rotates proportionally across all geographies and active categories. Partial completions at 30%, 60%, or 80% therefore yield balanced samples across every category. Pass `--order sequential` on a new run to disable interleaving. Explicit `--ids` always preserve caller order. The preset uses native sampler defaults, `1024_cascade` geometry, 2048 textures, 300,000 target faces, and SPZ with the existing SPLAT fallback. The supported radial cargo-octocopter recipe gets a cached authored guide and native `1536_cascade` geometry. Guides are distinct from Qwen output and have their own input hashes. Existing valid configured-model references are reused. Guides apply when a fresh reference image is needed. Use a separate output/state pair to replace older references. Each distinct geometry/texture/container preset receives its own prerequisite check before its first pending item. This includes a switch to guided geometry. The pipeline still cannot automatically establish exact product fidelity, mechanical alignment, collision quality, or suitability for a simulator.

## Remove automatic login recovery

```bash
./atlas uninstall
```

This pauses the job and removes only this controller's user LaunchAgent. Saved plans, logs, outputs, and QA remain. The next Start reinstalls the service.
