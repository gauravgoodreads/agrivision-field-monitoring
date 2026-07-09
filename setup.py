import argparse
from pathlib import Path

from esp32_config import write_arduino_template
from edge_inference import export_onnx


def main():
    parser = argparse.ArgumentParser(description="Setup AgriVision field monitoring")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--write-firmware", action="store_true")
    args = parser.parse_args()
    if args.export_onnx:
        p = export_onnx()
        print(f"ONNX model exported: {p}")
    if args.write_firmware:
        p = write_arduino_template()
        print(f"Firmware template: {p}")


if __name__ == "__main__":
    main()
