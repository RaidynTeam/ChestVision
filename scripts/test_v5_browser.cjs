/* Run against a local gui.py --offline server. Argument: original 1104.png. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const root = path.resolve(__dirname, "..");
const play = require(path.join(root, ".cache/browser/node_modules/playwright-core"));
const base = process.env.CHESTVISION_URL || "http://127.0.0.1:7861";
const screenshots = path.join(root, "docs/screenshots/v5");
const runs = path.join(root, "outputs/gui_runs");
const logFile = path.join(root, "outputs/v5-browser-verification.json");
const log = { externalAttempts: [], javascriptErrors: [], runs: [] };
const read = file => JSON.parse(fs.readFileSync(file, "utf8"));
const sha = bytes => crypto.createHash("sha256").update(bytes).digest("hex");

async function main() {
  const input = fs.readFileSync(process.argv[2]);
  assert.equal(sha(input), "e18393b6eda24d6bc151e30eb60d5b720531db5c92ea3b368ffa56aafd8ef374");
  fs.mkdirSync(screenshots, { recursive: true });
  const browser = await play.chromium.launch({
    executablePath: process.env.EDGE_PATH ||
      "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    headless: true,
    args: ["--disable-background-networking", "--no-first-run", "--disable-features=Translate"]
  });
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
  page.setDefaultTimeout(45000);
  await page.route("**/*", route => {
    const url = new URL(route.request().url());
    if (["data:", "blob:"].includes(url.protocol) || new URL(base).origin === url.origin)
      return route.continue();
    log.externalAttempts.push(url.href);
    return route.abort();
  });
  page.on("pageerror", error => log.javascriptErrors.push(error.stack || error.message));
  const tab = name => page.getByRole("tab", { name, exact: true }).click();
  const text = value => page.getByText(value, { exact: false }).first().waitFor();
  const radio = (id, label) => page.locator(id + " label").filter({ hasText: label }).click();
  const accordion = name => page.locator("#inputs").getByText(name, { exact: true }).click();

  async function shot(name) {
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForFunction(() => Array.from(document.images)
      .filter(image => image.getClientRects().length && image.getBoundingClientRect().top < innerHeight)
      .every(image => image.complete && image.naturalWidth > 0));
    await page.screenshot({path: path.join(screenshots, name + ".png"), animations: "disabled"});
  }

  async function run(label, button, device) {
    console.log("Starting", label);
    const previous = new Set(fs.readdirSync(runs));
    await page.getByRole("button", { name: button, exact: true }).click();
    await text("Running local inference");
    await page.getByText(/full job before ZIP|Experiment stopped/).first().waitFor({timeout: 180000});
    assert.match(await page.locator("#summary-line").innerText(), /full job before ZIP/);
    const fresh = fs.readdirSync(runs).filter(file => !previous.has(file));
    assert.equal(fresh.length, 1);
    const directory = path.join(runs, fresh[0]);
    const report = read(path.join(directory, "evaluation.json"));
    const boxes = read(path.join(directory, "original/detection/bounding_boxes.json"));
    assert.deepEqual(report.errors, []);
    assert.equal(report.device, device);
    assert.equal(report.filename, "1104.png");
    assert.equal(report.bits, 8);
    assert.equal(report.reference, null);
    assert.equal(sha(fs.readFileSync(path.join(directory, "original/input.png"))), sha(input));
    assert.deepEqual(report.results.original.dual_box.metrics, {});
    assert.equal(report.results.original.dual_box.embeddings_computed, 1);
    log.runs.push({label, directory, device, boxes: boxes.boxes,
      detectionSettings: report.detection_settings, diagnostics: boxes.diagnostics,
      methods: Object.keys(report.results.original), jobMs: report.job_ms_before_zip});
    fs.writeFileSync(logFile, JSON.stringify(log, null, 2));
    console.log(label, boxes.status, directory);
    return {directory, report, boxes};
  }

  try {
    await page.goto(base, { waitUntil: "domcontentloaded" });
    await text("Local inference ready");
    await page.locator("#upload-image input[type=file]")
      .setInputFiles({name: "1104.png", mimeType: "image/png", buffer: input});
    await text("Local upload");
    const standard = await run("Article Standard", "Run segmentation", "cuda");
    assert.equal(standard.boxes.status, "partial");
    assert.equal(standard.boxes.boxes.left, null);
    assert.equal(standard.boxes.boxes.both, null);
    await text("Left lung not detected");
    await shot("01-standard-partial");
    await tab("Bounding Boxes");
    await page.locator("#box-right img").waitFor();
    assert.equal(await page.locator("#box-left img").count(), 0);
    await text("Combined bounding box unavailable");
    await shot("02-boxes-partial");
    await tab("ROI Crops");
    await text("Left lung ROI unavailable");
    await tab("Masks");
    await text("SAM left lung prompt missing");
    await tab("Evaluation");
    await page.locator(".partial-warning:visible").getByText("Left lung not detected.", {exact: false}).waitFor();
    await tab("Results");

    await accordion("Advanced settings");
    await radio("#detection-profile", "Adaptive Detection");
    const adaptive = await run("Adaptive Detection", "Run segmentation", "cuda");
    assert.equal(adaptive.boxes.status, "complete");
    assert.deepEqual(adaptive.boxes.boxes.right, standard.boxes.boxes.right);
    assert.equal(adaptive.boxes.diagnostics.network_passes, 1);
    assert.equal(adaptive.boxes.boxes.left.provenance.source, "adaptive_yolo_candidate");
    assert.equal(adaptive.boxes.boxes.left.provenance.threshold, 0.50);
    assert.ok(Math.abs(adaptive.boxes.boxes.left.confidence - 0.697894) < 0.0001);
    assert.equal(await page.getByText("Left lung not detected.", {exact: false}).filter({visible: true}).count(), 0);
    await text("Adaptive recovery");
    await shot("03-adaptive-cuda");
    await tab("Bounding Boxes");
    await page.locator("#box-left img").waitFor();
    await page.locator("#box-both img").waitFor();
    await shot("04-boxes-recovered");
    await tab("Results");

    await radio("#detection-profile", "Article Standard");
    const confidence = page.locator("#detection-confidence input");
    await confidence.fill("0.60");
    await confidence.press("Tab");
    const cpu = await run("Custom threshold 0.60", "CPU retry", "cpu");
    assert.equal(cpu.report.detection_settings.confidence, 0.6);
    assert.equal(cpu.report.detection_settings.experimental, true);
    assert.equal(cpu.boxes.status, "complete");
    await shot("05-custom-cpu");

    await page.getByRole("button", {name: "Restore validated settings", exact: true}).click();
    await page.waitForFunction(() => Number(document.querySelector("#detection-confidence input").value) === 0.7);
    await accordion("Advanced settings");
    await radio("#model-choice", "Compare All");
    await accordion("Overlay controls");
    const heart = page.getByLabel("Show Heart (HybridGNet)", {exact: true});
    await heart.and(page.locator("input:not(:checked)")).waitFor();
    await accordion("Manual SAM Prompt — Experimental");
    await page.locator("#manual-side input").click();
    await page.locator("#manual-side").getByRole("option", {name: "Anatomical left", exact: true}).click();
    await page.locator("#manual-xyxy textarea").fill("1650,450,2225,1510");
    const manual = await run("Compare All + manual prompt", "Run segmentation", "cuda");
    assert.equal(manual.boxes.status, "partial");
    assert.equal(manual.boxes.boxes.left, null);
    const methods = manual.report.results.original;
    assert.ok(methods.hybridgnet && methods.single_box && methods.dual_box && methods.manual_prompt);
    assert.deepEqual(methods.manual_prompt.metrics, {});
    assert.ok(methods.manual_prompt.lung_area_px > 0);
    assert.equal(methods.dual_box.manual_request.accepted, true);
    assert.equal(manual.report.manual.source, "operator_supplied");
    await page.locator("#manual-result img").waitFor();
    await shot("06-compare-manual");
    const figure = page.locator("#primary-view img");
    const before = await figure.getAttribute("src");
    await heart.check();
    await page.waitForFunction(src => document.querySelector("#primary-view img")?.src !== src,
      await figure.evaluate(img => img.src));
    assert.notEqual(await figure.getAttribute("src"), before);
    await shot("07-compare-heart-enabled");
    await heart.uncheck();
    await radio("#model-choice", "HybridGNet");
    await heart.and(page.locator("input:checked")).waitFor();
    assert.deepEqual(log.externalAttempts, []);
    assert.deepEqual(log.javascriptErrors, []);
  } catch (error) {
    log.summary = await page.locator("#summary-line").innerText().catch(() => null);
    console.error(log.summary);
    await shot("debug-failure").catch(() => {});
    throw error;
  } finally {
    fs.writeFileSync(logFile, JSON.stringify(log, null, 2));
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
