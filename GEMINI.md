
# Project Overview

This project is a MATLAB example demonstrating how to perform 3D object detection in LiDAR point clouds using a Complex-YOLO v4 deep learning network. The project provides a complete workflow, including:

*   **Data Handling:** Downloading and preprocessing the PandaSet dataset.
*   **Data Transformation:** Converting 3D point clouds into a 2D bird's-eye-view (BEV) representation.
*   **Network Training:** Training a YOLO v4 object detection model on the BEV images.
*   **Inference:** Detecting objects in new point cloud data.
*   **Evaluation:** Evaluating the model's performance using metrics like Average Orientation Similarity (AOS).

The core of the example is to train a network to detect objects (cars, trucks, pedestrians) in BEV images and then project these 2D detections back into the 3D point cloud space to create 3D bounding boxes.

## Key Technologies

*   **MATLAB:** The entire project is written in MATLAB.
*   **Deep Learning Toolbox™:** Used for creating, training, and evaluating the YOLO v4 network.
*   **Computer Vision Toolbox™:** Used for BEV image creation and evaluation metrics.
*   **Lidar Toolbox™:** Used for point cloud processing and visualization.
*   **Complex-YOLO v4:** The object detection architecture used.

# Building and Running

This is a MATLAB project and does not have a conventional build process. The project is run by executing the MATLAB scripts.

## Running the Main Example

The main example can be run by opening `LidarObjectDetectionUsingComplexYOLOV4Example.mlx` or `LidarObjectDetectionUsingComplexYOLOV4Example.m` in MATLAB and running the script.

The script will:
1.  Download the PandaSet dataset (5.2 GB).
2.  Preprocess the data, which involves converting point clouds to BEV images.
3.  Train the Complex-YOLO v4 network (this can take several hours).
4.  Evaluate the trained model.
5.  Run inference on a test sample and visualize the results.

**Note:** By default, the script is set to download a pretrained model instead of performing the training. To enable training, set the `doTraining` variable to `true` in `LidarObjectDetectionUsingComplexYOLOV4Example.m`.

## Running Minimal Inference

A minimal inference script is provided in `minimal_inference.m`. This script loads a pretrained model and performs object detection on a single point cloud file (`frame_000001_pointcloud_sdk.ply`). To run it:

1.  Ensure the pretrained model exists at `models/complex-yolov4/tiny-complex-yolov4.mat`. If not, run the main example script once to download it.
2.  Open `minimal_inference.m` in MATLAB and run it.

The script will:
1.  Load the point cloud and the pretrained detector.
2.  Convert the point cloud to a BEV image.
3.  Run detection on the BEV image.
4.  Display the 2D detections on the BEV image.
5.  Transfer the 2D detections to 3D bounding boxes in the point cloud.
6.  Display the 3D detections and save the results to the `results/` directory.

# Development Conventions

*   The code is written in MATLAB's scripting language.
*   Helper functions are used to encapsulate specific functionalities (e.g., `transformPCtoBEV.m`, `transferbboxToPointCloud.m`).
*   The main logic is contained within a single script, `LidarObjectDetectionUsingComplexYOLOV4Example.m`, which can also be viewed as an interactive MATLAB Live Script (`.mlx`).
*   The project relies on several MATLAB toolboxes, as listed in the overview.
