import argparse

import cv2
import numpy as np
import torch
from PIL import Image

import groundingdino.datasets.transforms as T
from groundingdino.util.inference import annotate, load_model, predict


def transform_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """Convert an OpenCV BGR frame into model input."""
    image_source = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_pil = Image.fromarray(image_source)
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image_transformed, _ = transform(image_pil, None)
    return image_source, image_transformed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Grounding DINO webcam demo")
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="groundingdino/config/GroundingDINO_SwinT_OGC.py",
        help="path to model config",
    )
    parser.add_argument(
        "-p",
        "--weights",
        type=str,
        default="weights/groundingdino_swint_ogc.pth",
        help="path to model checkpoint",
    )
    parser.add_argument(
        "-t",
        "--prompt",
        type=str,
        default="person . chair . cup .",
        help="text prompt for open-set detection",
    )
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--cpu-only", action="store_true", help="run inference on CPU")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cpu" if args.cpu_only else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")
    model = load_model(args.config, args.weights, device=device)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    print(f"Prompt: {args.prompt}", flush=True)
    print("Press 'q' to quit.", flush=True)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame from camera.", flush=True)
            break

        try:
            image_source, image_tensor = transform_frame(frame)
            boxes, logits, phrases = predict(
                model=model,
                image=image_tensor,
                caption=args.prompt,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold,
                device=device,
            )
            annotated = annotate(
                image_source=image_source,
                boxes=boxes,
                logits=logits,
                phrases=phrases,
            )
        except Exception as exc:
            print(f"Inference failed on frame {frame_idx}: {exc}", flush=True)
            break

        cv2.imshow("Grounding DINO Webcam", annotated)
        frame_idx += 1
        if frame_idx == 1 or frame_idx % 10 == 0:
            print(f"frame={frame_idx} detections={list(phrases)}", flush=True)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Stopped after {frame_idx} frames.", flush=True)


if __name__ == "__main__":
    main()
