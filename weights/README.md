# Model Weights

Place trained detector weights in this directory:

- `yolov5s_best.pt` for the YOLOv5s detector.
- `yolov8n_best.pt` for the YOLOv8n detector.

The live application loads only one model at a time. Press `M` during runtime to switch models; the previous model is released and CUDA cache is cleared before loading the next one.

Recommended workflow:

1. Prepare the dataset with `python3 preprocess_dataset.py --ilp /path/to/ilp --datacluster /path/to/datacluster`.
2. Train on Colab or a stronger GPU machine.
3. Copy `best.pt` from the training run into this directory using the filenames above.
4. Run `python3 main.py --model yolov5s` or `python3 main.py --model yolov8n`.
