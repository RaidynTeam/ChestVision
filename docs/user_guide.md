# ChestVision user guide

1. Run `launch_demo.bat` from the ChestVision project. The browser opens at `http://127.0.0.1:7860`.
2. Select a bundled example or upload a PNG or JPEG with standard frontal orientation. The patient's right appears on the viewer's left.
3. Choose HybridGNet, Single Box, Dual Box, or Compare All. Dual Box is the default. Use Advanced Settings to add Derived Single Box to Compare All.
4. Click **Run segmentation**. The Results tab shows the image and overlays. Method status and any CUDA or worker failures are shown above the tabs. **CPU retry** reruns the current selection on CPU.
5. Inspect the preprocessing, box coordinates, native crops, raw and postprocessed masks, landmarks and current evaluation. Use **Download Complete Experiment** to retrieve the native files, or choose an individual artifact.
6. In Robustness, enable occlusion and set the horizontal/vertical position and dimensions in percent. The preview updates immediately. Run the model again to compare both inputs. Box coordinates and measurements stay in the original image frame.

The four local examples include both held-out and prior benchmark cases. Only built-in paired examples have automatic access to the manual reference masks. Uploaded files remain unpaired even when their names match a bundled case. For unpaired inputs the interface reports timing, area and status while accuracy metrics show N/A. Arbitrary external reference-mask uploads are outside the current interface.

**Presentation view** keeps the image, model and run controls prominent. **Reset experiment** clears the current session's displayed results and returns to the default local example. It preserves previously saved experiments. **Restore validated settings** resets Figure 5 preprocessing and the component area threshold. Changes affect the next run and are labeled experimental.

A red HybridGNet overlay denotes the heart. Green and blue denote the anatomical right and left lungs. Amber denotes a joint region. HybridGNet displays its three organ masks and counts of 44 right-lung, 50 left-lung, and 26 heart landmarks. Lung-only evaluation excludes the heart.

See [presentation checklist](presentation_checklist.md) and [scope and limitations](release.md).
