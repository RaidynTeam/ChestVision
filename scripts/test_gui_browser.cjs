/* Run against gui.py --offline. Uses the locally installed Microsoft Edge. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const root = path.resolve(__dirname, "..");
const { execFileSync } = require("node:child_process");
const play = require(path.join(root, ".cache/browser/node_modules/playwright-core"));
const base = process.env.CHESTVISION_URL || "http://127.0.0.1:7860";
const out = path.join(root, "docs/screenshots");
const runs = path.join(root, "outputs/gui_runs");
const log = { externalAttempts: [], javascriptErrors: [], modes: [] };

async function main() {
  fs.mkdirSync(out, { recursive: true });
  const browser = await play.chromium.launch({
    executablePath: process.env.EDGE_PATH ||
      "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    headless: true,
    args: ["--disable-background-networking", "--no-first-run", "--disable-features=Translate"]
  });
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, acceptDownloads: true });
  const page = await context.newPage();
  page.setDefaultTimeout(75000);
  await page.route("**/*", route => {
    const url = new URL(route.request().url());
    if (url.protocol === "data:" || url.protocol === "blob:" ||
        ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)) return route.continue();
    log.externalAttempts.push(url.href);
    return route.abort();
  });
  let phase = "startup";
  page.on("pageerror", err => {
    log.javascriptErrors.push({phase, stack: err.stack || err.message});
    console.error(phase, err.stack || err.message);
  });
  const tab = async label => { phase = label; await page.getByRole("tab", { name: label, exact: true }).click(); };
  const screenshot = async (name, focus) => {
    if (focus) await page.locator(focus).scrollIntoViewIfNeeded();
    else await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForFunction(() => Array.from(document.images).filter(image =>
      image.getClientRects().length && image.getBoundingClientRect().top < innerHeight)
      .every(image => image.complete && image.naturalWidth > 0));
    await page.screenshot({ path: path.join(out, name + ".png"), fullPage: false, animations: "disabled" });
  };
  const names = () => fs.readdirSync(runs);
  async function go(button, expected, device) {
    phase = expected.join(",") + " " + device;
    const before = new Set(names());
    await page.getByRole("button", { name: button, exact: true }).click();
    await page.getByText("Running local inference", { exact: false }).waitFor();
    await page.getByText("full job before ZIP", { exact: false }).waitFor({ timeout: 350000 });
    const newRuns = names().filter(file => !before.has(file));
    assert.equal(newRuns.length, 1, "one fresh run per click");
    const directory = path.join(runs, newRuns[0]);
    const report = JSON.parse(fs.readFileSync(path.join(directory, "evaluation.json"), "utf8"));
    assert.deepEqual(report.errors, [], "no worker errors");
    assert.equal(report.device, device);
    assert.deepEqual(Object.keys(report.results.original).sort(), [...expected].sort());
    log.modes.push({
      directory, mode: report.mode, device, example: report.example,
      reference: report.reference, bits: report.bits,
      complete: Object.fromEntries(Object.entries(report.results.original).map(([method,r]) =>
        [method, { status: r.detection_status, area: r.lung_area_px,
                   dice: (r.metrics.postprocessed || r.metrics.raw)?.combined?.dice ?? null,
                   inference_ms: r.inference_ms, embeddings: r.embeddings_computed }])),
      robustness: report.robustness,
    });
    fs.writeFileSync(path.join(root, "outputs/browser-verification.json"), JSON.stringify(log, null, 2));
    return { directory, report };
  }
  async function choose(label) {
    await page.locator("#model-choice label").filter({ hasText: label }).click();
    await page.getByText("Results appear here after inference", { exact: false }).waitFor();
  }
  try {
    await page.goto(base, { waitUntil: "domcontentloaded" });
    await page.getByRole("heading", { name: "ChestVision", exact: true }).waitFor();
    await page.getByText("Local inference ready", { exact: false }).waitFor();
    await screenshot("01-startup");
    if (process.argv.includes("--startup")) return;

    const machine = process.env.CHESTVISION_DEVICE || "cuda";
    const dual = await go("Run segmentation", ["dual_box"], machine);
    assert.equal(dual.report.bits, fs.readFileSync(path.join(root, "assets/montgomery/images/MCUCXR_0019_0.png"))[24]);
    assert.equal(dual.report.reference, "MCUCXR_0019_0");
    assert.equal(dual.report.results.original.dual_box.embeddings_computed, 1);
    await screenshot("04-dual-box");
    await tab("Preprocessing");
    await page.getByText("Three-channel stack", { exact: true }).waitFor();
    await screenshot("06-preprocessing");
    await tab("Bounding Boxes");
    await page.locator("#box-both img").waitFor();
    await screenshot("07-boxes");
    await tab("ROI Crops");
    await page.getByText("Both lungs ·", { exact: false }).first().waitFor();
    await screenshot("08-crops");

    await tab("Results");
    await choose("HybridGNet");
    const hybrid = await go("Run segmentation", ["hybridgnet"], machine);
    assert.deepEqual(hybrid.report.results.original.hybridgnet.landmark_counts,
      { right_lung: 44, left_lung: 50, heart: 26 });
    await screenshot("02-hybridgnet");
    await tab("Landmarks");
    await page.locator("#landmark-view img").waitFor();
    await screenshot("09-landmarks");

    await tab("Results");
    await choose("Single Box");
    const input = path.join(root, "outputs/ui-tests/MCUCXR_0068_0.png");
    fs.mkdirSync(path.dirname(input), { recursive: true });
    if (!fs.existsSync(input)) {
      execFileSync(path.join(root, ".venv/Scripts/python.exe"), ["-c",
        "from pathlib import Path; import numpy as np; from core.figure5 import read_native, write_png; src=read_native(Path('assets/montgomery/images/MCUCXR_0068_0.png')); write_png(Path('outputs/ui-tests/MCUCXR_0068_0.png'), src.astype(np.uint16)*257 if src.dtype==np.uint8 else src)"
      ], { cwd: root });
    }
    await page.locator("#upload-image input[type=file]").setInputFiles(input);
    await page.getByText("Local upload · source unknown", { exact: false }).waitFor();
    const single = await go("Run segmentation", ["single_box"], machine);
    assert.equal(single.report.bits, 16);
    assert.equal(single.report.reference, null, "upload with a known dataset filename is unpaired");
    assert.deepEqual(single.report.results.original.single_box.metrics, {});
    assert.deepEqual(fs.readFileSync(path.join(single.directory, "original/input.png")), fs.readFileSync(input));
    await screenshot("03-single-box");
    await tab("Evaluation");
    await page.getByText("N/A · No paired manual reference", { exact: false }).waitFor();
    await page.getByText("Previously Evaluated Benchmark Results", { exact: true }).waitFor();
    await tab("Results");
    const cpu = await go("CPU retry", ["single_box"], "cpu");
    assert.equal(cpu.report.reference, null);

    await page.getByRole("button", { name: "Reset experiment", exact: true }).click();
    await page.getByText("NIH Montgomery", { exact: false }).first().waitFor();
    await choose("Compare All");
    await page.getByText("Advanced settings", { exact: true }).click();
    await page.getByText("Include Derived Single Box in Compare All", { exact: true }).click();
    await tab("Robustness");
    await page.getByText("Enable occlusion", { exact: true }).click();
    await page.getByText("Occlusion preview ·", { exact: false }).waitFor();
    await tab("Results");
    const comparison = await go("Run segmentation", ["hybridgnet", "single_box", "dual_box", "derived_single_box"], machine);
    assert.equal(comparison.report.robustness.length, 4);
    assert.equal(comparison.report.results.original.dual_box.embeddings_computed, 1);
    assert.equal(comparison.report.results.occluded.derived_single_box.embeddings_computed, 1);
    await screenshot("05-compare-all");
    await tab("Evaluation");
    await page.getByText("Current combined lung Dice", { exact: true }).waitFor();
    await page.getByText("Final masks", { exact: true }).click();
    await page.waitForFunction(() => document.querySelectorAll("#metric-table tbody tr").length === 8);
    await screenshot("10-evaluation");
    await tab("Robustness");
    await page.getByText("Applied rectangle in original XYXY pixels", { exact: false }).waitFor();
    await screenshot("11-occlusion", "#robust-output-gallery");
    await tab("Downloads");
    const anchor = page.locator("#archive a").first();
    await anchor.waitFor();
    const response = await context.request.head(await anchor.getAttribute("href")
      .then(url => new URL(url, base).href));
    assert.ok(response.ok(), "browser can access the generated ZIP");
    log.zip_served = response.status();
    const protectedAsset = await context.request.get(base + "/gradio_api/file=" +
      encodeURIComponent(path.join(root, "models/yolo/lung_detection.pt")));
    assert.equal(protectedAsset.status(), 403, "checkpoint is outside browser file access");
    log.protected_asset_http = protectedAsset.status();
    assert.deepEqual(log.externalAttempts, []);
    assert.deepEqual(log.javascriptErrors, []);
    log.completed = true;
  } catch (error) {
    await page.screenshot({ path: path.join(root, "outputs/browser-debug.png") });
    throw error;
  } finally {
    fs.writeFileSync(path.join(root, "outputs/browser-verification.json"), JSON.stringify(log, null, 2));
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
