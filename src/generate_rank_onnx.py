import os
import torch
import torchvision

def main():
    print("Generating MobileNetV3 ONNX model...")
    # Initialize a small MobileNetV3 architecture
    model = torchvision.models.mobilenet_v3_small(num_classes=13)
    model.eval()

    # Create dummy input: 1 batch, 3 channels, 224x224 image
    dummy_input = torch.randn(1, 3, 224, 224)

    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    onnx_path = "models/rank_model.onnx"

    # Export to ONNX format
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print(f"Successfully generated and saved ONNX model to: {onnx_path}")

if __name__ == "__main__":
    main()
