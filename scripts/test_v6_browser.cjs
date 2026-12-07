/* V6 browser verification. Run the offline app on CUDA and the optional second URL on CPU. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const { chromium } = require("../.cache/browser/node_modules/playwright-core");
const root = path.resolve(__dirname, "..");
const example = path.join(root, "assets/montgomery/images/MCUCXR_0019_0.png");
const screens = path.join(root, "docs/screenshots/v6");
const runs = path.join(root, "outputs/gui_runs");
const output = path.join(root, "outputs/v6-browser");
const record = { runs: [], screenshots: [], errors: [], external: [] };
const base = process.env.CHESTVISION_URL || "http://127.0.0.1:7860";
const cpu = process.env.CHESTVISION_CPU_URL;
const sha = data => crypto.createHash("sha256").update(data).digest("hex");
const subset = (...labels) => ["Results", ...labels];
const yolo = ["Preprocessing", "Bounding Boxes", "ROI Crops", "Masks"];
const removed = ["Advanced settings", "Overlay controls", "CPU retry", "Local example",
  "Presentation view", "Local inference ready", "Methodology", "Downloads", "Robustness",
  "Manual SAM Prompt — Experimental", "Current model provenance"];

async function main() {
  fs.mkdirSync(screens, {recursive:true});
  fs.mkdirSync(output, {recursive:true});
  const browser = await chromium.launch({executablePath: process.env.EDGE_PATH ||
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"});
  try {
    async function open(url, width, height) {
      const page = await browser.newPage({viewport:{width,height}, colorScheme:"dark", acceptDownloads:true});
      page.on("pageerror", error => record.errors.push(error.message));
      await page.route("**/*", route => {
        const request = new URL(route.request().url());
        if (request.origin === new URL(url).origin || ["blob:", "data:"].includes(request.protocol))
          return route.continue();
        record.external.push(request.href); return route.abort();
      });
      page.setDefaultTimeout(30000);
      await page.goto(url);
      await page.getByRole("heading", {name:"ChestVision",exact:true}).waitFor();
      return page;
    }
    const page = await open(base, 1920, 1080);
    const tab = async (label, current=page) => current.getByRole("tab", {name:label,exact:true}).click();
    const tabs = async current => current.getByRole("tab").allTextContents().then(labels => labels.map(text => text.trim()));
    const button = (current, name) => current.getByRole("button", {name,exact:true});
    const choose = (label, current=page) => current.locator("#model-choice label").filter({hasText:label}).click();
    const ready = (current=page) => current.locator("#export-zip:enabled").waitFor({timeout:180000});
    const disabled = async (current=page) => {
      for (const id of ["png","txt","zip"]) await current.locator("button#export-" + id + ":disabled").waitFor();
    };
    const expectImages = (selector, count) => page.waitForFunction(([query, expected]) =>
      document.querySelectorAll(query + " img").length === expected, [selector, count]);
    const upload = (file, current=page) => current.locator("#upload-image input[type=file]").setInputFiles(file);
    const noOverflow = async current => {
      assert.equal(await current.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1), false);
      assert.equal(await current.evaluate(() => getComputedStyle(document.documentElement).colorScheme), "light");
    };
    async function shot(name, current=page, target=null) {
      await noOverflow(current);
      if (target) await current.locator(target).scrollIntoViewIfNeeded();
      else await current.evaluate(() => window.scrollTo(0,0));
      await current.waitForFunction(() => Array.from(document.images)
        .filter(img => img.getClientRects().length && img.getBoundingClientRect().top < innerHeight)
        .every(img => img.complete && img.naturalWidth > 0));
      await current.screenshot({path:path.join(screens,name+".png"), animations:"disabled"});
      record.screenshots.push(name+".png");
    }
    async function infer(label, visible, current=page, device="cuda", file=example) {
      console.log("Running", label, device);
      const prior = new Set(fs.readdirSync(runs));
      await button(current,"Run Segmentation").click();
      await current.locator("#summary-line").getByText("Running segmentation…").waitFor();
      await current.waitForFunction(() => {
        const node = document.querySelector(".result-status");
        return node && /success|warning|error/.test(node.className);
      },{},{timeout:180000});
      assert.doesNotMatch(await current.locator("#summary-line").innerText(), /segmentation failed|please upload|model assets unavailable/i);
      await ready(current);
      const ids = fs.readdirSync(runs).filter(name=>!prior.has(name));
      assert.equal(ids.length,1);
      const dir = path.join(runs,ids[0]);
      const row = JSON.parse(fs.readFileSync(path.join(dir,"evaluation.json")));
      assert.deepEqual(row.errors, []);
      assert.equal(row.mode,label);
      assert.equal(row.device,device);
      assert.equal(sha(fs.readFileSync(path.join(dir,"original/input.png"))),sha(fs.readFileSync(file)));
      assert.deepEqual(await tabs(current),visible);
      record.runs.push({directory:dir, label, device, reference: row.reference, settings:row.detection_settings});
      console.log("Verified", label, dir);
      return {id:ids[0],dir,row};
    }
    async function download(id, name) {
      const pending = page.waitForEvent("download");
      await page.locator("#export-"+id).click();
      const item = await pending;
      const target = path.join(output,name);
      await item.saveAs(target);
      return target;
    }

    assert.deepEqual(await tabs(page),["Results"]);
    await disabled();
    assert.equal(await page.locator("#model-choice input:checked").count(),1);
    for (const text of removed) assert.equal(await page.getByText(text,{exact:true}).count(),0);
    await shot("01-startup-1920");
    await button(page,"Run Segmentation").click();
    await page.getByText("Please upload a chest X-ray.",{exact:true}).waitFor();
    await upload(example);
    await page.locator("#source-caption strong").waitFor();
    const dual = await infer("YOLOv5 + SAM ViT-B — Dual Box",subset(...yolo,"Evaluation"));
    assert.equal(dual.row.reference,"MCUCXR_0019_0");
    assert.equal(dual.row.bits,fs.readFileSync(example)[24]);
    assert.equal(dual.row.detection_settings.profile,"Adaptive Detection");
    assert.deepEqual(Object.keys(dual.row.results.original),["dual_box"]);
    await shot("02-dual-box-1920");
    await tab("Preprocessing");
    await expectImages("#preprocessing-images",6);
    await shot("03-preprocessing");
    await tab("Bounding Boxes");
    await expectImages("#box-images",4);
    await shot("04-bounding-boxes");
    await tab("ROI Crops");
    await expectImages("#crop-images",3);
    await shot("05-roi-crops");
    await tab("Masks");
    await expectImages("#raw-masks",3);
    await expectImages("#post-masks",3);
    await shot("06-masks");
    await tab("Evaluation");
    await page.getByText("Accuracy metrics compare combined lung masks", {exact:false}).waitFor();
    await shot("07-evaluation");
    const png = await download("png","overlay.png");
    assert.equal(sha(fs.readFileSync(png)),sha(fs.readFileSync(path.join(dual.dir,"original/dual_box/sam_overlay.png"))));
    await page.locator("#png-artifact input").click();
    const selected = page.waitForResponse(async response => response.url().includes("/run/predict") &&
      response.ok() && (await response.text()).includes("input.png"));
    await page.getByRole("option",{name:"Original X-ray",exact:true}).click();
    await selected;
    const original = await download("png","original.png");
    assert.equal(sha(fs.readFileSync(original)),sha(fs.readFileSync(example)));
    const txt = await download("txt","summary.txt");
    assert.match(fs.readFileSync(txt,"utf8"),/Right lung native XYXY:.*\r?\nRight lung confidence:/);
    assert.match(fs.readFileSync(txt,"utf8"),/Detection profile: Adaptive Detection/);
    await download("zip","experiment.zip");
    await shot("08-export-controls",page,"#exports");

    await choose("HybridGNet");
    await disabled();
    assert.deepEqual(await tabs(page),["Results"]);
    const hybrid = await infer("HybridGNet",subset("Masks","Landmarks","Evaluation"));
    assert.deepEqual(hybrid.row.results.original.hybridgnet.landmark_counts,{right_lung:44,left_lung:50,heart:26});
    await shot("09-hybridgnet");
    await tab("Landmarks");
    await page.getByText("120",{exact:true}).waitFor();
    await shot("10-landmarks");

    await choose("Single Box");
    await disabled();
    const single = await infer("YOLOv5 + SAM ViT-B — Single Box",subset(...yolo,"Evaluation"));
    assert.deepEqual(Object.keys(single.row.results.original),["single_box"]);
    await tab("Bounding Boxes");
    await expectImages("#box-images",1);
    await tab("ROI Crops");
    await expectImages("#crop-images",1);

    await choose("Compare All");
    await disabled();
    const compare = await infer("Compare All",subset(...yolo,"Landmarks","Evaluation"));
    assert.deepEqual(Object.keys(compare.row.results.original),["hybridgnet","single_box","dual_box"]);
    await page.setViewportSize({width:2560,height:1440});
    await shot("11-compare-all-2560");
    await expectImages("#result-images",4);
    await download("png","comparison.png");
    await page.setViewportSize({width:1366,height:768});
    await noOverflow(page);
    await page.setViewportSize({width:390,height:844});
    await noOverflow(page);
    await button(page,"Reset").click();
    await disabled();
    await page.getByText("Upload a chest X-ray to get started.",{exact:true}).waitFor();
    assert.deepEqual(await tabs(page),["Results"]);
    assert.ok(await page.locator("#model-choice label").filter({hasText:"Dual Box"}).locator("input").isChecked());

    if (cpu) {
      const other = await open(cpu, 1920,1080);
      const input = process.env.CHESTVISION_16BIT_INPUT || example;
      await upload({name:"MCUCXR_0019_0.png",mimeType:"image/png",buffer:fs.readFileSync(input)},other);
      await other.locator("#source-caption strong").waitFor();
      const result = await infer("YOLOv5 + SAM ViT-B — Dual Box",subset(...yolo,"Evaluation"),other,"cpu",input);
      assert.equal(result.row.bits,fs.readFileSync(input)[24]);
      if (input !== example) {
        assert.equal(result.row.reference,null);
        await tab("Evaluation",other);
        await other.getByText("Accuracy metrics are N/A",{exact:false}).waitFor();
      }
      await other.close();
    }
    if (process.env.CHESTVISION_MISSING_INPUT) {
      await page.setViewportSize({width:1920,height:1080});
      const fixture = process.env.CHESTVISION_MISSING_INPUT;
      await upload(fixture);
      await page.locator("#source-caption strong").waitFor();
      console.log("Running missing-output fixture");
      await button(page,"Run Segmentation").click();
      await page.locator("#summary-line").getByText("Running segmentation…").waitFor();
      await page.locator("#summary-line .error").waitFor({timeout:180000});
      await page.getByText("No segmentation overlay available.",{exact:false}).waitFor();
      await tab("Bounding Boxes");
      await page.getByText("Combined bounding box unavailable.",{exact:false}).last().waitFor();
      record.missingOutput = true;
    }
    if (process.env.CHESTVISION_ADAPTIVE_INPUT) {
      await page.setViewportSize({width:1920,height:1080});
      await button(page,"Reset").click();
      await disabled();
      const challenge = process.env.CHESTVISION_ADAPTIVE_INPUT;
      await upload(challenge);
      await page.locator("#source-caption strong").waitFor();
      const result = await infer("YOLOv5 + SAM ViT-B — Dual Box",subset(...yolo,"Evaluation"),page,"cuda",challenge);
      assert.equal(result.row.reference,null);
      await page.getByText("Left lung recovered using adaptive detection",{exact:false}).waitFor();
      const boxes = JSON.parse(fs.readFileSync(path.join(result.dir,"original/detection/bounding_boxes.json")));
      assert.equal(boxes.boxes.left.provenance.source,"adaptive_yolo_candidate");
      assert.equal(boxes.boxes.left.provenance.threshold,.50);
      record.adaptiveRecovery = {leftConfidence:boxes.boxes.left.confidence, source:boxes.boxes.left.provenance.source};
    }
    assert.deepEqual(record.external,[]);
    assert.deepEqual(record.errors,[]);
  } finally {
    fs.writeFileSync(path.join(output,"browser.json"),JSON.stringify(record,null,2));
    await browser.close();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
