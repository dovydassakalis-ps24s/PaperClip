from ultralytics import YOLO

def main():
    # 1) Load COCO-pretrained YOLOv8 model
    model = YOLO("yolov8n.pt")      # you can change to yolov8s.pt, m, l, x

    # 2) Train on your CVAT → YOLO dataset
    model.train(
        data="datasets/data.yaml",  # path to your data.yaml
        epochs=80,
        imgsz=640,
        batch=32,
        device="cpu",   # "0" = first GPU, "cpu" = CPU only
        lr0=0.001,      # initial learning rate
        # ---- Data augmentation options ----
        degrees=10.0,   # random rotation ±10°
        translate=0.1,  # random translation up to 10% of image size
        scale=0.5,      # random scaling gain
        shear=2.0,      # small shear
        # Flips
        flipud=0.0,     # vertical flip
        fliplr=0.5,     # horizontal flip with 50% probability
        # Advanced augmentations
        mosaic=1.0,     # enable mosaic (mix 4 images)
        mixup=0.1,      # mixup 10% of the time
    )

    # 3) The best model is automatically saved here by Ultralytics:
    # runs/detect/train/weights/best.pt
    print("Training finished. Check: runs/detect/train/weights/best.pt")

if __name__ == "__main__":
    main()
