"""Minimal ChestVision layout and run-scoped event bindings for Gradio 5.42."""
import gradio as gr

from core.contracts import ROOT
from core.demo_assets import DUAL_MODE, MODES
from ui.controller import TABS, empty, experiment, png_download, upload_changed

HEADER = """
<header id="masthead">
  <h1>ChestVision</h1>
  <p>Comparative Medical Image Segmentation</p>
  <small>CMPE 425 — Group 1 — Topic 14</small>
</header>
"""
DISCLAIMER = '<p id="study-footer">Educational research prototype. Not intended for clinical diagnosis.</p>'


def gallery(label, columns=3, rows=2, **kwargs):
    return gr.Gallery(label=label, columns=columns, rows=rows, object_fit="contain",
                      height="auto", preview=False, show_label=False,
                      show_download_button=False, **kwargs)


def build(readiness, device):
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                           font=("Segoe UI", "Arial", "sans-serif"))
    theme.set(button_primary_background_fill="#2563eb", button_primary_background_fill_hover="#1d4ed8",
              button_primary_text_color="#ffffff", body_background_fill="#f5f7fa")
    css = (ROOT / "ui/styles.css").read_text(encoding="utf-8")
    with gr.Blocks(theme=theme, css=css, title="ChestVision", analytics_enabled=False) as demo:
        run_id = gr.State()
        gr.HTML(HEADER, container=False)
        with gr.Row(elem_id="workspace"):
            with gr.Column(scale=0, min_width=0, elem_id="inputs"):
                upload = gr.File(file_types=[".png", ".jpg", ".jpeg"], label="Upload image · PNG or JPEG",
                                 elem_id="upload-image", height=102, type="filepath")
                caption = gr.HTML("", container=False, elem_id="source-caption")
                mode = gr.Radio(choices=MODES, value=DUAL_MODE, label="Model", elem_id="model-choice")
                run = gr.Button("Run Segmentation", variant="primary", elem_id="run-button")
                reset = gr.Button("Reset", elem_id="reset-button")
            with gr.Column(scale=1, min_width=0, elem_id="results-area"):
                summary = gr.HTML("", elem_id="summary-line", container=False)
                with gr.Tabs(selected="results", elem_id="results-tabs") as tabs:
                    with gr.Tab("Results", id="results"):
                        placeholder = gr.HTML("""
                          <div class="empty-view">
                            <svg viewBox="0 0 40 40" width="38" height="38" fill="none" aria-hidden="true">
                              <rect x="7" y="7" width="26" height="26" rx="4" stroke="currentColor" stroke-width="1.5"/>
                              <path d="m8 27 8-8 6 6 3-3 8 8" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
                              <circle cx="25" cy="15" r="2" fill="currentColor"/>
                            </svg>
                            <strong>Segmentation preview</strong>
                            <span>Upload a chest X-ray to get started.</span>
                          </div>
                        """, container=False)
                        images = gallery("Result images", 2, visible=False, elem_id="result-images")
                    with gr.Tab("Preprocessing", id="preprocessing", visible=False) as prep_tab:
                        gr.Markdown("The three-channel SAM input stacks the normalized, CLAHE and gamma-corrected views.")
                        prep = gallery("Figure 5 preprocessing", elem_id="preprocessing-images")
                    with gr.Tab("Bounding Boxes", id="boxes", visible=False) as box_tab:
                        box_note = gr.Markdown(elem_classes=["panel-warning"])
                        boxes = gallery("Bounding boxes", elem_id="box-images")
                    with gr.Tab("ROI Crops", id="crops", visible=False) as crop_tab:
                        crop_note = gr.Markdown(elem_classes=["panel-warning"])
                        crops = gallery("Native ROI crops", elem_id="crop-images")
                    with gr.Tab("Masks", id="masks", visible=False) as mask_tab:
                        mask_note = gr.Markdown(elem_classes=["panel-warning"])
                        with gr.Column(visible=False) as organ_panel:
                            gr.Markdown("### HybridGNet organ masks")
                            organs = gallery("HybridGNet organ masks", elem_id="organ-masks")
                        with gr.Row(visible=False, elem_id="mask-pair") as stages:
                            with gr.Column(min_width=0):
                                gr.Markdown("### Raw")
                                raw = gallery("Raw masks", 3, elem_id="raw-masks")
                            with gr.Column(min_width=0):
                                gr.Markdown("### Postprocessed")
                                post = gallery("Postprocessed masks", 3, elem_id="post-masks")
                    with gr.Tab("Landmarks", id="landmarks", visible=False) as landmark_tab:
                        counts = gr.Markdown()
                        landmark = gr.Image(label="HybridGNet landmarks", interactive=False, height="min(620px, 67vh)",
                                            show_download_button=False, show_label=False, elem_id="landmark-view")
                    with gr.Tab("Evaluation", id="evaluation", visible=False) as evaluation_tab:
                        evaluation_note = gr.Markdown()
                        metrics = gr.HTML()
                with gr.Row(elem_id="exports"):
                    selection = gr.Dropdown(label="PNG image", choices=[], value=None, interactive=False,
                                            elem_id="png-artifact", min_width=0, scale=0, container=False, visible=False)
                    png = gr.DownloadButton("Export PNG", interactive=False, elem_id="export-png")
                    txt = gr.DownloadButton("Export TXT", interactive=False, elem_id="export-txt")
                    archive = gr.DownloadButton("Export ZIP", interactive=False, elem_id="export-zip")
        gr.HTML(DISCLAIMER, container=False)
        tab_outputs = [prep_tab, box_tab, crop_tab, mask_tab, landmark_tab, evaluation_tab]
        outputs = [run_id, summary, placeholder, images, prep, boxes, box_note, crops, crop_note, organs,
                   organ_panel, raw, post, stages, mask_note, landmark, counts, metrics, evaluation_note,
                   selection, png, txt, archive, tabs, *tab_outputs]

        def image_gallery(value):
            return gr.update(value=value, visible=bool(value))

        def download(value):
            return gr.update(value=value, interactive=bool(value))

        def render(state):
            selected = state["png"]
            return [state["run_id"], state["status"], gr.update(visible=not state["images"]),
                    image_gallery(state["images"]), image_gallery(state["prep"]), image_gallery(state["boxes"]),
                    state["box_note"], image_gallery(state["crops"]), state["crop_note"],
                    image_gallery(state["organ_masks"]), gr.update(visible=bool(state["organ_masks"])),
                    state["raw"], state["post"], gr.update(visible=bool(state["raw"] or state["post"])),
                    state["mask_note"], state["landmark"], state["counts"], state["metrics"],
                    state["evaluation_note"], gr.update(choices=state["choices"], value=selected, interactive=bool(selected), visible=bool(selected)),
                    download(png_download(state["run_id"], selected)), download(state["txt"]), download(state["zip"]),
                    gr.update(selected="results"), *[gr.update(visible=tab in state["tabs"]) for tab in TABS]]

        def changed(file):
            description, state = upload_changed(file)
            return [description, *render(state)]

        def controls(enabled):
            return [gr.update(interactive=enabled) for _ in locked]

        def pending():
            return [*render(empty("Running segmentation…")), *controls(False)]

        def execute(file, choice):
            return [*render(experiment(file, choice, device, readiness)), *controls(True)]

        locked = [upload, mode, run, reset]
        upload.upload(changed, inputs=upload, outputs=[caption, *outputs], queue=False, api_name=False)
        upload.clear(changed, inputs=upload, outputs=[caption, *outputs], queue=False, api_name=False)
        mode.input(changed, inputs=upload, outputs=[caption, *outputs], queue=False, api_name=False)
        reset.click(lambda: [None, DUAL_MODE, "", *render(empty())], outputs=[upload, mode, caption, *outputs],
                    queue=False, api_name=False)
        run.click(pending, outputs=[*outputs, *locked], queue=False, api_name=False,
                  show_progress="hidden").then(execute, inputs=[upload, mode], outputs=[*outputs, *locked],
                                               concurrency_id="inference", concurrency_limit=1,
                                               show_progress="hidden", api_name=False)
        selection.input(lambda current, selected: download(png_download(current, selected)),
                        inputs=[run_id, selection], outputs=png, queue=False, api_name=False)
    return demo
