
"""
VisionPort Session: YOLO Inference Wrapper and Tensor Contracts

Run:
    python yolo_inference_wrapper.py

Run inference + ONNX export:
    python yolo_inference_wrapper.py --export
"""

from pathlib import Path
import argparse
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO


# =========================================================
# 1. PROJECT PATHS AND INFERENCE SETTINGS
# =========================================================

# Your project currently stores these files in the root folder.
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "yolov8n.pt"
IMAGE_PATH = BASE_DIR / "data" / "idd" / "IDD_DATASET" / "IDD_DATASET" / "Image_5.png"

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 100

# Start with CPU, as in the session document.
DEVICE = "cpu"


# =========================================================
# 2. YOLO INFERENCE WRAPPER
# =========================================================

class YOLOInferenceWrapper:
    """
    Input contract:
        images: float32 [B, 3, H, W]
        RGB, values in [0, 1]
        H and W must be multiples of 32.

    Output contract:
        detections: float32 [B, max_detections, 6]
        columns = x1, y1, x2, y2, confidence, class_id

        valid_counts: int64 [B]
    """

    def __init__(
        self,
        model_path,
        device="cpu",
        conf=0.25,
        iou=0.45,
        max_detections=100
    ):

        # Check whether the checkpoint exists.
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {Path(model_path).resolve()}"
            )

        # Load the YOLO model.
        self.model = YOLO(str(model_path))

        # Store inference settings.
        self.device = device
        self.conf = conf
        self.iou = iou
        self.max_detections = max_detections


    # -----------------------------------------------------
    # 3. INPUT VALIDATION
    # -----------------------------------------------------

    def validate_input(self, images):

        # Input must be a PyTorch tensor.
        if not isinstance(images, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

        # Input must have 4 dimensions: B, C, H, W.
        if images.ndim != 4:
            raise ValueError("Expected shape [B, 3, H, W].")

        batch, channels, height, width = images.shape

        # Three RGB channels are required.
        if channels != 3:
            raise ValueError(
                f"Expected 3 RGB channels; received {channels}."
            )

        # Batch cannot be empty.
        if batch < 1:
            raise ValueError("Batch size must be at least one.")

        # Height and width must be divisible by 32.
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(
                "Height and width must be multiples of 32."
            )

        # Tensor must use float32.
        if images.dtype != torch.float32:
            raise TypeError(
                "Input tensor must be torch.float32."
            )

        # Reject NaN and infinite values.
        if not torch.isfinite(images).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        # Pixel values must be normalized between 0 and 1.
        if images.min().item() < 0.0 or images.max().item() > 1.0:
            raise ValueError(
                "Input values must be in [0.0, 1.0]."
            )


    # -----------------------------------------------------
    # 4. RUN INFERENCE
    # -----------------------------------------------------

    @torch.inference_mode()
    def __call__(self, images):

        # Validate the tensor before inference.
        self.validate_input(images)

        # Run YOLO prediction.
        results = self.model.predict(
            source=images,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_detections,
            device=self.device,
            verbose=False
        )

        batch = images.shape[0]

        # Create a fixed-size output tensor.
        detections = torch.zeros(
            (batch, self.max_detections, 6),
            dtype=torch.float32
        )

        # Stores the number of real detections for each image.
        valid_counts = torch.zeros(
            (batch,),
            dtype=torch.int64
        )

        # Process each image's results.
        for index, result in enumerate(results):

            # Skip if no objects were detected.
            if result.boxes is None or len(result.boxes) == 0:
                continue

            # Extract bounding-box coordinates.
            xyxy = (
                result.boxes.xyxy
                .detach()
                .cpu()
                .to(torch.float32)
            )

            # Extract confidence scores.
            confidence = (
                result.boxes.conf
                .detach()
                .cpu()
                .to(torch.float32)
            )

            # Extract predicted class IDs.
            class_id = (
                result.boxes.cls
                .detach()
                .cpu()
                .to(torch.float32)
            )

            # Combine into six columns.
            rows = torch.cat(
                (
                    xyxy,
                    confidence.unsqueeze(1),
                    class_id.unsqueeze(1)
                ),
                dim=1
            )

            # Respect the maximum number of detections.
            count = min(
                rows.shape[0],
                self.max_detections
            )

            # Copy detections into fixed-size tensor.
            detections[index, :count] = rows[:count]

            # Record the number of valid rows.
            valid_counts[index] = count

        return detections, valid_counts


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def image_to_tensor(image_path, image_size):

    # Open image and convert it to RGB.
    image = Image.open(image_path).convert("RGB")

    # Resize image to 640 x 640.
    image = image.resize((image_size, image_size))

    # Convert image to NumPy array.
    array = np.array(image, copy=True)

    # Convert NumPy array into PyTorch tensor.
    # HWC -> CHW
    tensor = torch.from_numpy(array).permute(2, 0, 1)

    # Convert uint8 [0, 255] -> float32 [0, 1].
    tensor = tensor.to(torch.float32) / 255.0

    # Add batch dimension.
    # [3, H, W] -> [1, 3, H, W]
    return tensor.unsqueeze(0).contiguous()


# =========================================================
# 6. OPTIONAL ONNX EXPORT
# =========================================================

def export_onnx(model_path, image_size, device):

    # Load the model.
    model = YOLO(str(model_path))

    # Export to ONNX.
    output_path = model.export(
        format="onnx",
        imgsz=image_size,
        opset=17,
        dynamic=False,
        simplify=False,
        half=False,
        device=device
    )

    print("ONNX export completed:", output_path)


# =========================================================
# 7. MAIN PROGRAM
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--export",
        action="store_true",
        help="Also export the model to ONNX."
    )

    args = parser.parse_args()

    # Create wrapper and load model.
    wrapper = YOLOInferenceWrapper(
        MODEL_PATH,
        DEVICE,
        CONFIDENCE_THRESHOLD,
        IOU_THRESHOLD,
        MAX_DETECTIONS
    )

    # Convert image into the required tensor.
    input_tensor = image_to_tensor(
        IMAGE_PATH,
        IMAGE_SIZE
    )

    # Print input contract.
    print("\n========== INPUT CONTRACT ==========")
    print("Shape:", tuple(input_tensor.shape))
    print("Dtype:", input_tensor.dtype)
    print(
        "Range:",
        (
            input_tensor.min().item(),
            input_tensor.max().item()
        )
    )

    # Run inference.
    detections, valid_counts = wrapper(input_tensor)

    # Print output contract.
    print("\n========== OUTPUT CONTRACT ==========")
    print("Detections shape:", tuple(detections.shape))
    print("Detections dtype:", detections.dtype)
    print("Valid counts shape:", tuple(valid_counts.shape))
    print("Valid counts dtype:", valid_counts.dtype)
    print("Number of detections:", valid_counts.tolist())
    print("\n========== DETECTED OBJECTS ==========")
    for i in range(int(valid_counts[0])):
        detection = detections[0, i]
        class_id = int(detection[5])
        confidence = float(detection[4])
        class_name = wrapper.model.names[class_id]
        print(
            f"{i + 1}. {class_name} "
            f"(Confidence: {confidence:.2%})"
            )

    # Print first detection if one exists.
    if valid_counts[0].item() > 0:

        print(
            "First detection [x1, y1, x2, y2, conf, class]:",
            detections[0, 0].tolist()
        )

    else:
        print("No objects detected in the sample image.")

    # Export ONNX if requested.
    if args.export:
        export_onnx(
            MODEL_PATH,
            IMAGE_SIZE,
            DEVICE
        )


# Run main only when this script is executed directly.
if __name__ == "__main__":
    main()
