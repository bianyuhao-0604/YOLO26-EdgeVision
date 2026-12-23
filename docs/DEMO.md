# Demo Capture Guide

No prerecorded Jetson camera video is currently included. Add only real recordings from the validated local deployment.

## Recommended shots

1. A 20–40 second Jetson camera demo with visible boxes, class names, and confidence values.
2. A screenshot showing TensorRT FP16 inference and the local camera window.
3. A side-by-side FP32/FP16 benchmark table from `docs/benchmark.md`.
4. A terminal view of the local deployment command and successful exit.

## Recording

Use a screen recorder on Jetson or an external camera. Keep the clip small enough for GitHub and avoid recording people, screens, or documents that should remain private.

Suggested repository locations:

```text
assets/demo/jetson_camera_demo.gif
assets/demo/jetson_camera_demo.mp4
assets/demo/jetson_camera_screenshot.png
```

Large videos should be attached to a GitHub Release instead of committed to Git history. Do not generate synthetic detection frames or copy benchmark FPS into the camera overlay.

## README placement

After recording, reference `assets/demo/jetson_camera_demo.gif` from the Jetson Deployment section and confirm that the linked file exists before committing.

Update `docs/development_log.md` with the recording source and actual runtime conditions.
