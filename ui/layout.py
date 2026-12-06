"""ChestVision dashboard and event wiring for Gradio 5.42."""
from html import escape

import gradio as gr

from core.contracts import ROOT
from core.detection_settings import ADAPTIVE, STANDARD
from core.demo_assets import COMPARE, DEFAULTS, DUAL_MODE, EXAMPLES, MODES
from ui.controller import default_heart, empty, experiment, file_download, filter_metrics, img, input_preview, render, safe_run
from ui.results import benchmark

START = "MCUCXR_0019_0"
OCCLUSION = (False, 32, 30, 25, 30)
def gallery(label, columns=3, **kwargs):
    return gr.Gallery(label=label, columns=columns, object_fit="contain", height="auto",
                      rows=1, preview=False, show_download_button=False, **kwargs)


def image(label, **kwargs):
    return gr.Image(label=label, interactive=False, height=kwargs.pop("height", 280),
                    show_download_button=False, **kwargs)


def header(preflight, device):
    all_ready = (all(value == "Verified" for value in preflight["models"].values())
                 and all(preflight["examples"].values())
                 and (device != "cuda" or preflight["cuda"]))
    badge = "Local inference ready" if all_ready else "Check local assets"
    return f"""
    <div id="masthead">
      <div>
        <h1>ChestVision</h1>
        <p class="subtitle">Comparative Medical Image Segmentation</p>
        <p class="ident">CMPE 425 — Group 1 — Topic 14</p>
        <p class="disclaimer">Educational research prototype. Not intended for clinical diagnosis.</p>
      </div>
      <div class="ready {'unready' if not all_ready else ''}">{device.upper()} · {badge}</div>
    </div>
    """


def build(preflight, device):
    theme = gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                           font=("Segoe UI", "Arial", "sans-serif"))
    theme.set(button_primary_background_fill_dark="#327cf5",
              button_primary_text_color_dark="#ffffff", body_text_color_dark="#f0f5ff")
    source_preview, hidden_preview, source_text = input_preview(None, START, *OCCLUSION)
    with gr.Blocks(title="ChestVision", theme=theme, analytics_enabled=False,
                   css=(ROOT / "ui/styles.css").read_text(encoding="utf-8"),
                   head="<script>document.documentElement.classList.add('dark');</script>") as demo:
        run_id = gr.State()
        cuda_state, cpu_state = gr.State(device), gr.State("cpu")
        gr.HTML(header(preflight, device))
        with gr.Row():
            with gr.Column(scale=3, min_width=305, elem_id="inputs"):
                gr.Markdown("### Input & execution")
                example = gr.Dropdown(choices=[(f"{key} — {label}", key) for key,label in EXAMPLES.items()],
                                      value=START, label="Local example", elem_id="examples")
                upload = gr.File(file_types=[".png", ".jpg", ".jpeg"], type="filepath",
                                 height=108, label="Upload PNG or JPEG", elem_id="upload-image")
                info = gr.Markdown(source_text, elem_id="input-details")
                mode = gr.Radio(choices=MODES, value=DUAL_MODE, label="Model", elem_id="model-choice")
                run_button = gr.Button("Run segmentation", variant="primary", elem_id="run-button")
                with gr.Row():
                    cpu_retry = gr.Button("CPU retry", size="sm", elem_id="cpu-retry")
                    reset = gr.Button("Reset experiment", size="sm", elem_id="reset-run")
                presentation = gr.Checkbox(value=False, label="Presentation view")
                with gr.Column() as details:
                    gr.Markdown("Use a standard frontal chest radiograph. The patient's anatomical right appears on the viewer's left.",
                                elem_id="study-note")
                    with gr.Accordion("Overlay controls", open=False):
                        opacity = gr.Slider(.15, .8, value=.43, step=.01, label="Overlay opacity")
                        show_right = gr.Checkbox(True, label="Show Right Lung")
                        show_left = gr.Checkbox(True, label="Show Left Lung")
                        heart = gr.Checkbox(True, label="Show Heart (HybridGNet)")
                        landmarks = gr.Checkbox(True, label="Show Landmarks")
                        contours = gr.Checkbox(True, label="Show Contours")
                        show_reference = gr.Checkbox(True, label="Show available manual lung masks")
                    with gr.Accordion("Advanced settings", open=False):
                        derived = gr.Checkbox(False, label="Include Derived Single Box in Compare All",
                                              elem_id="derived-control")
                        gr.Markdown("Custom preprocessing is experimental and leaves the benchmark unchanged.")
                        gamma = gr.Number(DEFAULTS[0], label="Gamma correction")
                        clip = gr.Number(DEFAULTS[1], label="CLAHE clip limit")
                        tiles = gr.Number(DEFAULTS[2], label="CLAHE grid", precision=0)
                        area = gr.Number(DEFAULTS[3], label="Minimum component area (256-space px)", precision=0)
                        gr.Markdown("#### Dual Box detector")
                        profile = gr.Radio((STANDARD, ADAPTIVE), value=STANDARD, label="Detection profile",
                                           elem_id="detection-profile")
                        confidence = gr.Number(.70, minimum=.10, maximum=1, label="YOLO confidence threshold",
                                               elem_id="detection-confidence")
                        nms_iou = gr.Number(.60, minimum=.10, maximum=1, label="NMS IoU threshold")
                        resolution = gr.Dropdown((256, 384, 512, 640), value=256,
                                                 label="Experimental detector resolution (px)")
                        gr.Markdown("Adaptive recovery starts at the validated settings. Custom Dual Box thresholds or "
                                    "detector resolutions are experimental. SAM always uses the 256 × 256 stack.")
                        default_button = gr.Button("Restore validated settings", size="sm")
                    with gr.Accordion("Manual SAM Prompt — Experimental", open=False) as manual_panel:
                        gr.Markdown("Enter a box for an automatically missing lung in the original image. "
                                    "Manual SAM Prompt — Not Automatic YOLO Detection.")
                        manual_side = gr.Dropdown([("Anatomical right", "right_lung"),
                                                   ("Anatomical left", "left_lung")],
                                                  value=None, label="Manual prompt side", elem_id="manual-side")
                        manual_xyxy = gr.Textbox(label="Manual prompt XYXY (original pixels)",
                                                 placeholder="x1, y1, x2, y2", elem_id="manual-xyxy")
            with gr.Column(scale=10, min_width=600):
                summary = gr.Markdown("Choose a local example or upload an image. Results appear here after inference.",
                                      elem_id="summary-line")
                with gr.Tabs(elem_id="results-tabs") as tabs:
                    with gr.Tab("Results", id="results"):
                        with gr.Row():
                            original = image("Original radiograph", value=source_preview, elem_id="original-view")
                            primary = image("Segmentation overlay", elem_id="primary-view")
                        with gr.Row(visible=False) as second:
                            single = image("Original Single Box", elem_id="single-view")
                            dual = image("Dual Box", elem_id="dual-view")
                        with gr.Row():
                            derived_img = image("Derived Single Box", visible=False, height=255, elem_id="derived-view")
                            reference_img = image("Manual lung masks", visible=False, height=255)
                            manual_img = image("Manual SAM Prompt — Not Automatic YOLO Detection",
                                               visible=False, height=255, elem_id="manual-result")
                        gr.Markdown("Green = anatomical right · blue = anatomical left · "
                                    "muted red = HybridGNet heart · amber = combined prediction.")
                        with gr.Accordion("Current model provenance", open=False):
                            provenance = gr.JSON(label="Model checksums and pinned revisions")
                    with gr.Tab("Preprocessing", id="preprocessing"):
                        gr.Markdown("The Dual Box detector uses the normalized image. SAM encodes the complete three-channel stack, "
                                    "then receives the predicted YOLO boxes as prompts. The original Single Box detector retains "
                                    "its validated letterbox input.")
                        preprocessing = gallery("Figure 5 intermediate outputs")
                    with gr.Tab("Bounding Boxes", id="boxes"):
                        box_warning = gr.Markdown(elem_classes=["partial-warning"])
                        gr.Markdown("Amber is the derived enclosure. Green and blue show independent YOLO predictions.")
                        with gr.Row():
                            box_both = image("Both lungs · derived", height=225, elem_id="box-both")
                            box_right = image("Anatomical right", height=225, elem_id="box-right")
                            box_left = image("Anatomical left", height=225, elem_id="box-left")
                        box_all = image("All boxes", height=260)
                        joint = gallery("Original detector joint prediction")
                        coords = gr.JSON(label="Original XYXY, normalized coordinates, confidence and missing fields")
                    with gr.Tab("ROI Crops", id="crops"):
                        crop_warning = gr.Markdown(elem_classes=["partial-warning"])
                        crop_note = gr.Markdown("")
                        crops = gallery("Original-image ROI crops")
                        gr.Markdown("Use the download tab for the lossless crop PNGs. SAM uses the whole image.")
                    with gr.Tab("Masks", id="masks"):
                        mask_warning = gr.Markdown(elem_classes=["partial-warning"])
                        with gr.Row():
                            with gr.Column():
                                raw = gallery("Raw segmentation", 2)
                            with gr.Column():
                                post = gallery("Postprocessed segmentation", 2)
                        gr.Markdown("SAM applies component filtering, then 3 × 3 opening and closing. "
                                    "On the held-out cohort, Dual Box Dice rose slightly while Hausdorff distance increased.")
                        processing = gr.JSON(label="Component counts, pixel counts and kernel")
                    with gr.Tab("Landmarks", id="landmarks"):
                        landmark_image = image("HybridGNet contours and heart", height=380, elem_id="landmark-view")
                        landmark_note = gr.Markdown("Run HybridGNet to display organ landmarks.")
                    with gr.Tab("Evaluation", id="evaluation"):
                        eval_warning = gr.Markdown(elem_classes=["partial-warning"])
                        gr.Markdown("Metrics use combined lungs and native pixel distances. Inference time includes model computation "
                                    "and each method's input transforms. The run summary reports full job time before ZIP.")
                        chart = gr.HTML("<p>No current experiment.</p>", elem_id="current-chart")
                        metric_stage = gr.Radio(["All stages", "Final masks", "Raw masks"], value="All stages", label="Current metric table")
                        metrics = gr.HTML(elem_id="metric-table")
                        gr.Markdown(benchmark(), elem_id="benchmark-results")
                    with gr.Tab("Robustness", id="robustness"):
                        gr.Markdown("Black out a rectangle before inference. Prediction agreement compares the occluded mask with the original prediction.")
                        enabled = gr.Checkbox(False, label="Enable occlusion", elem_id="occlusion-switch")
                        with gr.Row():
                            x = gr.Slider(0, 99, OCCLUSION[1], step=1, label="Horizontal position (%)")
                            y = gr.Slider(0, 99, OCCLUSION[2], step=1, label="Vertical position (%)")
                            width = gr.Slider(1, 100, OCCLUSION[3], step=1, label="Width (%)")
                            height = gr.Slider(1, 100, OCCLUSION[4], step=1, label="Height (%)")
                        reset_occ = gr.Button("Reset occlusion", size="sm")
                        with gr.Row():
                            preview_a = image("Original preview", value=source_preview, height=210)
                            preview_b = image("Occlusion preview", value=hidden_preview, height=210)
                        gr.Markdown("Run segmentation to compare both inputs.")
                        rob_note = gr.Markdown("")
                        rob_gallery = gallery("Original versus occluded outputs", 2, elem_id="robust-output-gallery")
                        rob_table = gr.HTML()
                    with gr.Tab("Downloads", id="downloads"):
                        archive = gr.File(label="Download Complete Experiment", interactive=False, elem_id="archive")
                        select_artifact = gr.Dropdown(choices=[], label="Select an individual artifact")
                        file = gr.File(label="Individual artifact", interactive=False)
                    with gr.Tab("Methodology", id="methodology"):
                        gr.Markdown(
                            "### Mixed Software Application\n"
                            "ChestVision combines the official HybridGNet demo with a fine-tuned anatomical YOLOv5m detector, "
                            "Figure 5-inspired preprocessing, and the original generic Meta SAM ViT-B. The original YOLOv5m "
                            "joint prediction and the derived enclosure support separate Single Box comparisons. "
                            "The papers used different trained checkpoints or training procedures. The local evaluation is limited "
                            "to 19 held-out images from one site.\n\n"
                            "A model may return two boxes and still miss lung tissue in the segmentation. Standard frontal orientation "
                            "is assumed. The reference masks cover lungs only."
                        )
                        gr.JSON(preflight, label="Startup verification and model availability")
        render_outputs = [summary, original, primary, second, single, dual, derived_img, reference_img,
                          box_both, box_right, box_left, box_all, joint, coords, crops, crop_note, preprocessing,
                          raw, processing, post, provenance, landmark_image, landmark_note, metrics, chart,
                          rob_gallery, rob_table, rob_note, select_artifact, file, archive,
                          box_warning, crop_warning, mask_warning, eval_warning, manual_img]
        view_controls = [opacity, heart, landmarks, contours, show_reference, show_right, show_left]
        detect_controls = [profile, confidence, nms_iou, resolution, manual_side, manual_xyxy]
        detector_numbers = [confidence, nms_iou, resolution]
        locked = [upload, example, mode, run_button, cpu_retry, reset, enabled, x, y, width, height,
                  derived, gamma, clip, tiles, area, reset_occ, default_button, *detect_controls, metric_stage]
        opts = [upload, example, mode, derived]
        rest = [gamma, clip, tiles, area, enabled, x, y, width, height, *view_controls, *detect_controls]
        prep_inputs = [upload, example, enabled, x, y, width, height]
        prep_outputs = [preview_a, preview_b, info]

        def pending():
            return [None, *empty("**Running local inference…** Large images and CPU runs can take longer."),
                    *[gr.update(interactive=False) for _ in locked[:-1]],
                    gr.update(interactive=False, value="All stages")]

        def execute_job(*values):
            adaptive = values[-6] == ADAPTIVE
            return [*experiment(*values), *[gr.update(interactive=not (adaptive and control in detector_numbers))
                                            for control in locked]]

        for button, selection in ((run_button, cuda_state), (cpu_retry, cpu_state)):
            button.click(pending, outputs=[run_id, *render_outputs, *locked], queue=False,
                         show_progress="hidden", api_name=False).then(
                execute_job, inputs=[*opts, selection, *rest], outputs=[run_id, *render_outputs, *locked],
                concurrency_id="gpu", concurrency_limit=1, show_progress="minimal", api_name=False)

        def refresh(report_id, stage, *views):
            root = safe_run(report_id)
            if root is None:
                return [gr.skip() for _ in render_outputs]
            output = render(root, *views)
            output[23] = filter_metrics(report_id, stage)
            return output

        for control in view_controls:
            control.input(refresh, inputs=[run_id, metric_stage, *view_controls], outputs=render_outputs,
                          show_progress="hidden", api_name=False)
        metric_stage.input(filter_metrics, inputs=[run_id, metric_stage], outputs=metrics, api_name=False)
        select_artifact.input(file_download, inputs=[run_id, select_artifact], outputs=file, api_name=False)
        presentation.change(lambda value: gr.update(visible=not value), inputs=presentation,
                            outputs=details, queue=False, api_name=False)

        def invalidate():
            return None, *empty()

        def selected_original(*values):
            a, b, text = input_preview(*values)
            return img(a, "Original radiograph"), a, b, text

        changed = [original, *prep_outputs]
        for control, counterpart in ((upload.upload, example), (example.input, upload)):
            control(lambda: None, outputs=counterpart, queue=False, api_name=False).then(
                invalidate, outputs=[run_id, *render_outputs], queue=False, api_name=False).then(
                selected_original, inputs=prep_inputs, outputs=changed, queue=False, api_name=False)
        upload.clear(invalidate, outputs=[run_id, *render_outputs], queue=False, api_name=False).then(
            selected_original, inputs=prep_inputs, outputs=changed, queue=False, api_name=False)
        mode.input(lambda value: [default_heart(value), gr.update(visible=value in (DUAL_MODE, COMPARE)),
                                  None, *empty()], inputs=mode,
                   outputs=[heart, manual_panel, run_id, *render_outputs], queue=False, api_name=False).then(
            selected_original, inputs=prep_inputs, outputs=changed, queue=False, api_name=False)
        for control in (enabled, x, y, width, height):
            control.input(input_preview, inputs=prep_inputs, outputs=prep_outputs, queue=False,
                          show_progress="hidden", api_name=False)
        reset_occ.click(lambda: OCCLUSION, outputs=[enabled, x, y, width, height],
                        queue=False, api_name=False).then(input_preview, inputs=prep_inputs, outputs=prep_outputs,
                                                         queue=False, api_name=False)
        def detector_defaults(selected):
            return [gr.update(value=value, interactive=selected != ADAPTIVE) for value in (.70, .60, 256)]

        profile.input(detector_defaults, inputs=profile, outputs=detector_numbers, queue=False, api_name=False)
        default_button.click(lambda: [*DEFAULTS, STANDARD, *detector_defaults(STANDARD)],
                             outputs=[gamma, clip, tiles, area, profile, *detector_numbers],
                             queue=False, api_name=False)
        reset.click(lambda: [None, START, DUAL_MODE, False, *DEFAULTS, *OCCLUSION,
                             .43, True, True, True, True, True, True,
                             STANDARD, *detector_defaults(STANDARD), None, "", gr.update(visible=True), None, *empty()],
                    outputs=[upload, example, mode, derived, *rest, manual_panel, run_id, *render_outputs],
                    queue=False, api_name=False).then(selected_original, inputs=prep_inputs, outputs=changed,
                                                      queue=False, api_name=False)
    return demo
