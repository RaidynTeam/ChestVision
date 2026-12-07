# ChestVision release notes

The V6 presentation UI is on main. The [live demo guide](../LIVE_DEMO.md) covers installation and the current workflow. The private v1.0.0 release still supplies the verified fine-tuned detector.

## V4 historical record

The screenshots and per-run evidence in this section refer to the preserved local development archive.

The application uses the existing Gradio 5.42.0 and verified model assets. It binds to `127.0.0.1`, does not create a share tunnel, and does not download assets on request. The app removes the stock hosted iframe helper and external font hints from the in-memory Gradio template. It uses local system typography and English widget labels. The optional `--offline` flag guards Python DNS and sockets in both the server and inference workers; the browser test separately blocks external HTTP requests.

## Launch and testing

```powershell
.venv/Scripts/python.exe gui.py --preflight --offline
.venv/Scripts/python.exe gui.py --offline
# Or use .\launch_demo.bat for preflight-supported classroom startup and browser opening.
.venv/Scripts/python.exe gui.py --device cpu --offline --port 7861
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/verify_v3_artifacts.py
```

With the server running in one terminal, browser QA in a second terminal uses the installed Microsoft Edge. It requires the QA-only Playwright package in a local cache.

```powershell
$env:npm_config_cache="$PWD/.cache/npm"
npm install --prefix .cache/browser --no-save playwright-core@1.56.1
node scripts/test_gui_browser.cjs
```

The browser smoke script writes [actual UI screenshots](screenshots/) at 1920 × 1080 and its measured [verification record](../outputs/browser-verification.json). The upload QA fixture uses a real Montgomery radiograph stored in a 16-bit PNG container. The conversion is for transport testing and does not change benchmark inputs. Workers are sequential for memory stability and load their selected models per job. A Compare All or robustness run can take longer than a single-method run.

## Scope

This is an educational research prototype. It assumes standard frontal orientation, and the published detector thresholds are frozen. Ground truth comes from the bundled paired examples. An upload with a matching basename remains unpaired. HybridGNet and the generic SAM checkpoint use different training procedures and weights than the original studies. The preserved benchmark consists of 19 held-out images from a single site.

## Verified release evidence

The final browser run used Edge at 1920 × 1080 with browser requests restricted to loopback. All four modes ran actual CUDA inference, and CPU retry ran the original Single Box inference on the uploaded file. The four-method Compare All run evaluated the same original and occluded reference image and took 61.1 seconds before ZIP generation on the local RTX 4050 Laptop GPU. Each SAM arm reported one embedding across all compatible prompts.

| Browser run | Device | Current combined Dice |
| --- | --- | --- |
| Dual Box, MCUCXR_0019_0 | CUDA | 0.9556 |
| HybridGNet, MCUCXR_0019_0 | CUDA | 0.9781 |
| Original Single Box, uploaded 16-bit PNG | CUDA and CPU | N/A · no manual reference |
| Compare All, MCUCXR_0019_0 | CUDA | 0.9781 HybridGNet, 0.9403 Original Single Box, 0.8232 Derived Single Box, 0.9556 Dual Box |

The occlusion rectangle covered 1,477,814 pixels. Original–occluded Dice agreement was 0.9590 for HybridGNet, 0.7655 for original Single Box, 0.8100 for Derived Single Box, and 0.8809 for Dual Box on this demonstration image. These are prediction agreements for one artificial perturbation. See [browser record](../outputs/browser-verification.json).

All **22 automated tests passed**. Five experiment ZIPs passed CRC checks, nine exported ROI crops matched native source pixels exactly, and the archive was reachable from the browser (HTTP 200). A direct checkpoint request was refused (HTTP 403). The final browser run recorded zero external requests and zero JavaScript errors. The preflight passed in both auto and explicit CPU modes. [Automated tests](../outputs/gui-tests-final.log) · [ZIP verification](../outputs/gui-release-verification.json).

### Classroom screenshots

[Startup](screenshots/01-startup.png) · [HybridGNet](screenshots/02-hybridgnet.png) · [Single Box](screenshots/03-single-box.png) · [Dual Box](screenshots/04-dual-box.png) · [Compare All](screenshots/05-compare-all.png) · [Preprocessing](screenshots/06-preprocessing.png) · [Boxes](screenshots/07-boxes.png) · [ROI crops](screenshots/08-crops.png) · [Landmarks](screenshots/09-landmarks.png) · [Metrics](screenshots/10-evaluation.png) · [Occlusion](screenshots/11-occlusion.png).

### Source layout

- `gui.py`, `launch_demo.bat`, and `ui/` implement the loopback application, Windows launch, rendering and session controls.
- `core/demo_assets.py`, `demo_runner.py`, `demo_export.py`, `occlusion.py`, and `loopback_only.py` implement preflight, routing, native I/O, export and offline checks.
- `scripts/demo_worker.py` isolates engines. `scripts/segment_lungs.py` retains its CLI defaults and supports selecting the required SAM branches for the GUI.
- `scripts/test_gui_browser.cjs`, `scripts/verify_gui_release.py`, and `tests/test_demo.py` cover GUI interactions, ZIP integrity and the orchestration contracts.

To rerun the ZIP check after a browser test, use `.venv/Scripts/python.exe scripts/verify_gui_release.py`.

## v1.0.0 team handover

[Live demo and setup](../LIVE_DEMO.md) · [Frozen reports](../assets/frozen/README.md) · [Checkpoint checksums](../assets/frozen/SHA256SUMS.txt) · [Private GitHub Release](https://github.com/RaidynTeam/ChestVision-425/releases/tag/v1.0.0).

The GitHub publication retains the sequence, authorship, timestamps and messages of the development commits with GitHub noreply metadata and redacted private workspace paths. This changes their Git object IDs. The original commits are retained on a local archive branch.

The release checkout contains the frozen operating-point reports and benchmark summaries required by the GUI. Demo setup downloads paired NIH/NLM examples directly and verifies the upstream and custom checkpoints. The original private upload, local experiments, medical image exports, references and image-bearing screenshots stay in the local archive.

Release verification used Edge with loopback-only browser traffic and the bundled MCUCXR_0019_0 example. Compare All produced complete Dual Box detections with all three native crops and 44 right-lung, 50 left-lung, and 26 heart landmarks from HybridGNet. Postprocessed Dual Box Dice was 0.9556 on CUDA and 0.9556 on the independent CPU-only installation. HybridGNet Dice rounded to 0.9781 on both devices. All 30 automated tests passed on the CPU-only installation. [Evaluation screenshot without radiograph pixels](evidence/evaluation-v1.0.0.png).

## V6 interface and presentation exports

The desktop and laptop experience now uses one upload panel, four model choices and a result area. Changing the input or model clears old results and links. HybridGNet displays its three organ masks and landmarks, while Compare All uses a lung-only HybridGNet result and keeps the heart artifacts in the ZIP.

Dual Box and Compare All use the existing V5 recovery policy. An initial 0.70 pass preserves accepted predictions. Coverage checks at 0.50, 0.30 and 0.15 run only when an anatomical class is missing. Article Standard stays available through the frozen CLI. The GUI distinguishes these current results from the unchanged V3 benchmark.

The action bar exports a selected native PNG, a UTF-8 TXT summary or a complete run-scoped ZIP. Compare All generates a labeled image from the same input and its actual method overlays. An exact match to an installed Montgomery example provides paired manual masks. Other uploads show N/A for reference-dependent metrics.

Run the V6 browser checks with `node scripts/test_v6_browser.cjs` after launching the local server. Screenshots are saved in `docs/screenshots/v6/` in the local development archive. [User guide](user_guide.md) · [Frozen benchmark](../assets/frozen/README.md).

Verification passed 35 automated tests and real Edge runs for all four CUDA modes and CPU Dual Box. Edge checked 1920 × 1080 and 2560 × 1440, with additional horizontal-overflow checks at 1366 and 390 pixels. The tested session preserved a 16-bit upload byte for byte and verified the downloaded PNG, TXT and ZIP. An intentionally blank input reported complete detection failure. An existing local challenge case recovered its left box at confidence 0.697894. On the paired demonstration input, the standard detector boxes and six raw and final mask PNGs matched the Article Standard CLI byte for byte.
