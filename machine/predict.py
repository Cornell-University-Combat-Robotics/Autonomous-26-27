import ast
import os
import time
from dataclasses import dataclass
import cv2
import math
from dotenv import load_dotenv
from PIL import Image
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml
import numpy as np
import logging
import logging_config.logging_config 

logger = logging.getLogger(__name__)

# from template_model import TemplateModel # to run in machine

load_dotenv()

FONT = cv2.FONT_HERSHEY_SIMPLEX
DEBUG = False

class YoloModel():
    # General template for using YOLO to load model files and use them.

    def __init__(self, model_name, model_type, image_size, device=None, SEGMENT=False):
        self.segment = SEGMENT
        task = "segment" if SEGMENT else "detect"
        match model_type:
            case "TensorRT":
                # Works best on NVIDIA GPUs, engine file must be compiled on the PC that it is running on.
                model_extension = ".engine"
                self.model = YOLO(
                    f"./machine/models/{model_name}/{image_size}/{model_name}{model_extension}", task=task)
            case "ONNX":
                # Optimal for CPU performance
                model_extension = ".onnx"
                self.model = YOLO(
                    f"./machine/models/{model_name}/{image_size}/{model_name}{model_extension}", task=task)
            case "PT":
                # Default kinda
                model_extension = ".pt"
                self.model = YOLO(
                    f"./machine/models/{model_name}/{image_size}/{model_name}{model_extension}", task=task)
            case "OpenVINO":
                # Optimal for Intel CPUs, needs a lil work
                self.model = YOLO(
                    f"./machine/models/{model_name}/{image_size}/{model_name}_openvino_model/", task=task)
            case "CoreML":
                # Optimal for M-series Macs
                model_extension = ".mlpackage"
                self.model = YOLO(
                    f"./machine/models/{model_name}/{image_size}/{model_name}{model_extension}", task=task)
            case _:
                raise ValueError(
                    f"Invalid model type: {model_type}. Must be one of 'TensorRT', 'ONNX', 'PT', 'OpenVINO', or 'CoreML'.")

        self.device = device
        self.img_size = image_size
        # compiled_model = core.compile_model(model=model, device_name=device.value)

    def predict(self, img, confidence_threshold=0.10,show=False, track=False, rs=None):
        # Max_det = max number of detections, 3 for housebot + 2 bots. Stops YOLO from hallucinating extra bots when confidence is low. Iou=0.8 to prevent multiple detections on same bot.
        predict_kwargs = {
            "verbose": False, 
            "task": self.model.task,
            "imgsz": self.img_size, 
            # "max_det": 3,
            "conf": confidence_threshold
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device
            
        if track:
            # persist=True is required to link detections across video frames.
            # tracker="bytetrack.yaml" is usually the best default, but you can also try "botsort.yaml"
            predict_kwargs.pop("task")
            results = self.model.track(img, persist=True, tracker="bytetrack.yaml", **predict_kwargs)
        else:
            results = self.model(img, **predict_kwargs)

        result = results[0]

        # 1. BATCH EXTRACT EVERYTHING TO CPU ONCE
        # This is the secret sauce. .cpu().numpy() is faster than calling .tolist() inside a loop.
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        boxes_xywh = result.boxes.xywh.cpu().numpy()
        boxes_cls = result.boxes.cls.cpu().numpy()
        
        if track and result.boxes.id is not None:
            boxes_id = result.boxes.id.cpu().numpy()
        else:
            boxes_id = [None] * len(boxes_xyxy)

        # Extract masks if segmentation is active and available
        masks = None
        segments = None
        if self.segment and hasattr(result, 'masks') and result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            segments = result.masks.xy

        robots = []
        housebots = []
        class_names = getattr(result, "names", None) or getattr(self.model, "names", {})

        # 2. Iterate over the NumPy arrays (much faster)
        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i]
            cx, cy, _, _ = boxes_xywh[i]
            cls = int(boxes_cls[i])
            track_id = boxes_id[i]
            
            # This exists so we can test with other auton NHRL guy's model
            if isinstance(class_names, dict):
                class_name = str(class_names.get(cls, "")).lower()
            elif cls < len(class_names):
                class_name = str(class_names[cls]).lower()
            else:
                class_name = ""
            normalized_class_name = class_name.replace("_", "").replace(" ", "")

            # 3. Clip coordinates safely
            x1_c, y1_c = max(0, x1), max(0, y1) 
            x2_c, y2_c = min(700, x2), min(700, y2) # TODO: 700 should be pulled from somewhere, not just set here

            cropped_img = img[int(y1_c): int(y2_c), int(x1_c): int(x2_c)]

            # If segmentation is active, mask out pixels outside the detection mask
            segment_points = None
            if masks is not None and i < len(masks):
                # Resize mask to match original image dimensions
                full_mask = cv2.resize(masks[i], (img.shape[1], img.shape[0]))
                # Crop the mask to the bounding box and apply threshold
                mask_crop = (full_mask[int(y1_c): int(y2_c), int(
                    x1_c): int(x2_c)] > 0.5).astype(np.uint8)
                # Apply mask to the cropped image
                cropped_img = cv2.bitwise_and(
                    cropped_img, cropped_img, mask=mask_crop)

                if segments is not None and i < len(segments):
                    segment_points = segments[i].astype(np.int32)

            data = {
                "bbox": [[x1_c, y1_c], [x2_c, y2_c]],
                "center": [cx, cy],
                "img": cropped_img,
                "segment_points": segment_points
            }
            
            if track:
                data["track_id"] = track_id

            if normalized_class_name == "housebot" or (not class_name and cls == 0):
                housebots.append(data)
            else:
                robots.append(data)

        output = {"bots": robots, "housebot": housebots}
        return output

    def show_predictions(self, img, bots_dict):
        for label, bots in bots_dict.items():
            for bot in bots:
                # Choose color based on the class
                if "housebot" in label:
                    color = (0, 0, 255)  # Red for housebot
                else:
                    color = (255, 255, 255)  # White for bots

                # Draw segmentation outline and "cloud" if available
                if "segment_points" in bot and bot["segment_points"] is not None:
                    # Create a semi-transparent "cloud" overlay
                    overlay = img.copy()
                    cv2.fillPoly(overlay, [bot["segment_points"]], color)
                    cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
                    # Draw the sharp outline
                    cv2.polylines(img, [bot["segment_points"]],
                                  isClosed=True, color=color, thickness=2)
                else:
                    # Fallback to bounding box if no segmentation data
                    x_min, y_min = bot["bbox"][0]
                    x_max, y_max = bot["bbox"][1]
                    cv2.rectangle(img, (int(x_min), int(y_min)),
                                  (int(x_max), int(y_max)), color, 2)

        return img


@dataclass(slots=True)
class _TrackerInput:
    """Detections in the Results-like form BYTETracker reads: numpy arrays that index together."""

    xyxy: np.ndarray  # (N, 4) boxes in original-image pixels
    conf: np.ndarray  # (N,) detection confidence
    cls: np.ndarray  # (N,) class index

    @property
    def xywh(self) -> np.ndarray:
        """Boxes as (center x, center y, width, height)."""
        return np.concatenate(
            [(self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2, self.xyxy[:, 2:] - self.xyxy[:, :2]], axis=1
        )

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx: np.ndarray) -> "_TrackerInput":
        return _TrackerInput(self.xyxy[idx], self.conf[idx], self.cls[idx])


class CoreMLSegModel(YoloModel):
    """End-to-end YOLO segmentation model (e.g. NanoSegAaron) run straight through Core ML.

    Drop-in replacement for ``YoloModel(..., "CoreML", ..., SEGMENT=True)``: same ``predict`` and
    ``show_predictions`` methods and the same output dict. It skips Ultralytics' predict pipeline,
    which on an M2 spends ~8 ms per frame turning its float tensor back into a PIL image before
    the ~4 ms Core ML call. Here the frame goes straight from BGR uint8 to the model's image
    input, and masks are only evaluated inside each kept box.

    It mirrors Ultralytics' behavior step by step: letterbox (pad 114, centered), keep detections
    with conf > threshold (the model is end-to-end, so there is no NMS), drop detections whose
    mask is empty, threshold mask logits at 0, crop each mask to its detection box, and with
    ``track=True`` run Ultralytics' own BYTETracker (``bytetrack.yaml``) and report the tracker's
    smoothed boxes, exactly like ``model.track(persist=True)``.
    """

    def __init__(self, model_name: str, image_size: int) -> None:
        # Core ML only runs on macOS, so import it here rather than for every user of this module.
        import coremltools as ct

        path = f"./machine/models/{model_name}/{image_size}/{model_name}.mlpackage"
        # CPU_AND_NE runs on the Neural Engine and is what Ultralytics' CoreML backend uses.
        self.model = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
        spec = self.model.get_spec()
        meta = spec.description.metadata.userDefined
        if meta.get("task") != "segment" or meta.get("end2end") != "True":
            raise ValueError(f"{path} is not an end-to-end segmentation export")
        self._input_name = spec.description.input[0].name
        self._names = {int(k): str(v) for k, v in ast.literal_eval(meta["names"]).items()}
        self._tracker: BYTETracker | None = None
        self.segment = True
        self.device = None
        self.img_size = image_size

    def predict(
        self,
        img: np.ndarray,
        confidence_threshold: float = 0.10,
        show: bool = False,
        track: bool = False,
        rs: object = None,
    ) -> dict[str, list[dict]]:
        """Detects and segments robots and housebots in one BGR frame.

        Args:
            img: BGR uint8 frame (the warped arena).
            confidence_threshold: Keep detections scoring above this.
            show: Unused; kept so this matches YoloModel.predict.
            track: If True, assign ByteTrack ids and use the tracker's boxes.
            rs: Unused; kept so this matches YoloModel.predict.

        Returns:
            {"bots": [...], "housebot": [...]}. Each entry has "bbox" [[x1, y1], [x2, y2]],
            "center" [cx, cy], "img" (the box crop with pixels outside the mask set to black),
            "segment_points" (int32 (N, 2) mask outline) and, when tracking, "track_id".
        """
        h, w = img.shape[:2]
        boxed, gain, pad_x, pad_y = self._letterbox(img)
        outputs = self.model.predict(
            {self._input_name: Image.fromarray(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB))}
        )
        dets = next(v for v in outputs.values() if v.ndim == 3)[0]  # (300, 6 + nm)
        protos = next(v for v in outputs.values() if v.ndim == 4)[0]  # (nm, 160, 160)
        dets = dets[dets[:, 4] > confidence_threshold]

        # Boxes from letterboxed-input pixels to original-image pixels, clipped to the image.
        det_xyxy = dets[:, :4].astype(np.float32)
        det_xyxy[:, [0, 2]] = ((det_xyxy[:, [0, 2]] - pad_x) / gain).clip(0, w)
        det_xyxy[:, [1, 3]] = ((det_xyxy[:, [1, 3]] - pad_y) / gain).clip(0, h)
        n_coeffs, proto_h, proto_w = protos.shape
        logits = (dets[:, 6:] @ protos.reshape(n_coeffs, -1)).reshape(-1, proto_h, proto_w)
        stride = self.img_size / proto_w

        # Each detection's mask over its own box; drop detections whose mask is empty.
        det_regions = [self._pixel_region(box) for box in det_xyxy]
        det_masks = [
            self._mask_in_region(lg, region, box, gain, pad_x, pad_y, stride)
            for lg, region, box in zip(logits, det_regions, det_xyxy, strict=True)
        ]
        keep = np.array([m.any() for m in det_masks], dtype=bool)
        det_xyxy, dets, logits = det_xyxy[keep], dets[keep], logits[keep]
        det_regions = [r for r, k in zip(det_regions, keep, strict=True) if k]
        det_masks = [m for m, k in zip(det_masks, keep, strict=True) if k]

        # Rows to report: (box, detection index, track id). Like Ultralytics, when the tracker
        # returns nothing the raw detections are reported without ids.
        rows = [(det_xyxy[i], i, None) for i in range(len(dets))]
        if track:
            if self._tracker is None:
                self._tracker = BYTETracker(
                    IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
                )
            tracks = self._tracker.update(_TrackerInput(det_xyxy, dets[:, 4], dets[:, 5]), img)
            if len(tracks) > 0:
                boxes = tracks[:, :4].copy()
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
                rows = [(box, int(t[-1]), t[4]) for box, t in zip(boxes, tracks, strict=True)]

        robots = []
        housebots = []
        for box, i, track_id in rows:
            x1_c, y1_c, x2_c, y2_c = box
            region = (int(x1_c), int(y1_c), int(x2_c), int(y2_c))
            cropped_img = img[region[1] : region[3], region[0] : region[2]]
            mask_crop = self._mask_in_region(
                logits[i], region, det_xyxy[i], gain, pad_x, pad_y, stride
            )
            cropped_img = cv2.bitwise_and(cropped_img, cropped_img, mask=mask_crop)

            data = {
                "bbox": [[x1_c, y1_c], [x2_c, y2_c]],
                "center": [(x1_c + x2_c) / 2, (y1_c + y2_c) / 2],
                "img": cropped_img,
                "segment_points": self._largest_outline(det_masks[i], det_regions[i]),
            }
            if track:
                data["track_id"] = track_id

            class_name = self._names.get(int(dets[i, 5]), "").lower()
            if class_name.replace("_", "").replace(" ", "") == "housebot":
                housebots.append(data)
            else:
                robots.append(data)

        return {"bots": robots, "housebot": housebots}

    def _letterbox(self, img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Resizes and pads a frame to the model's square input, the way Ultralytics' LetterBox does.

        Args:
            img: BGR frame.

        Returns:
            The letterboxed frame, the resize gain, and the left and top padding in pixels.
        """
        h, w = img.shape[:2]
        size = self.img_size
        gain = min(size / h, size / w)
        new_w, new_h = round(w * gain), round(h * gain)
        dw, dh = (size - new_w) / 2, (size - new_h) / 2
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        if (w, h) != (new_w, new_h):
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if top or bottom or left or right:
            img = cv2.copyMakeBorder(
                img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
        return img, gain, left, top

    @staticmethod
    def _pixel_region(box: np.ndarray) -> tuple[int, int, int, int]:
        """Returns the whole-pixel region (x1, y1, x2, y2) that covers a float box."""
        x1, y1, x2, y2 = box
        return int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))

    @staticmethod
    def _mask_in_region(
        logit: np.ndarray,
        region: tuple[int, int, int, int],
        det_box: np.ndarray,
        gain: float,
        pad_x: int,
        pad_y: int,
        stride: float,
    ) -> np.ndarray:
        """Evaluates one detection's mask on the original-image pixels of a region.

        Samples the low-resolution mask logits bilinearly at each pixel's center (one warpAffine
        instead of upsampling the whole frame), thresholds at 0 (sigmoid 0.5), and zeroes pixels
        outside the detection's own box.

        Args:
            logit: (proto_h, proto_w) mask logits for this detection.
            region: Whole-pixel region (x1, y1, x2, y2) of the original image to evaluate.
            det_box: The detection's box (x1, y1, x2, y2) in original-image pixels.
            gain: Letterbox resize gain (input pixels per original pixel).
            pad_x: Letterbox left padding in input pixels.
            pad_y: Letterbox top padding in input pixels.
            stride: Input pixels per prototype pixel (4 for 640 / 160).

        Returns:
            uint8 mask of shape (y2 - y1, x2 - x1): 1 inside the object, 0 elsewhere.
        """
        x1, y1, x2, y2 = region
        if x2 <= x1 or y2 <= y1:
            return np.zeros((max(y2 - y1, 0), max(x2 - x1, 0)), dtype=np.uint8)
        # Output pixel (j, i) is original pixel (x1 + j, y1 + i); map its center to proto pixels.
        scale = gain / stride
        to_proto = np.array(
            [
                [scale, 0, ((x1 + 0.5) * gain + pad_x) / stride - 0.5],
                [0, scale, ((y1 + 0.5) * gain + pad_y) / stride - 0.5],
            ],
            dtype=np.float32,
        )
        sampled = cv2.warpAffine(
            logit.astype(np.float32),
            to_proto,
            (x2 - x1, y2 - y1),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        xs = np.arange(x1, x2) + 0.5
        ys = np.arange(y1, y2) + 0.5
        in_box = ((ys >= det_box[1]) & (ys < det_box[3]))[:, None] & (
            (xs >= det_box[0]) & (xs < det_box[2])
        )[None, :]
        return ((sampled > 0) & in_box).astype(np.uint8)

    @staticmethod
    def _largest_outline(mask: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray:
        """Returns the outline with the most points as int32 (N, 2) original-image pixels.

        This matches Ultralytics' ``masks.xy`` ("largest" strategy), traced at full resolution.
        """
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return np.zeros((0, 2), dtype=np.int32)
        outline = max(contours, key=len).reshape(-1, 2)
        return (outline + np.array(region[:2])).astype(np.int32)


# Main code block
if __name__ == "__main__":
    
    # TODO: Make this actually a useful test case!

    logger.debug("starting testing with PT model")
    predictor = YoloModel("100epoch11","PT")

    img_path = (
        os.getcwd() + "/main_files/12567_png.rf.6bb2ea773419cd7ef9c75502af6fe808.jpg"
    )
    img = cv2.imread(img_path)

    # cv2.imshow("Original image", img)
    # cv2.waitKey(0)

    start_time = time.time()
    bots = predictor.predict(img, show=True)
    end_time = time.time()
    elapsed = end_time - start_time
    logger.debug(f"elapsed time: {elapsed:.4f}")

    # predictor.show_predictions(img, bots)
