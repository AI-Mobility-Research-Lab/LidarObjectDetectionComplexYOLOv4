%% Minimal LiDAR Object Detection Inference using Complex YOLO v4
% This script demonstrates how to use a pretrained Complex YOLO v4 model
% to detect objects in a custom point cloud and visualize the results.

clear; clc; close all;

% Create results directory
resultsDir = 'results';
if ~exist(resultsDir, 'dir')
    mkdir(resultsDir);
end

%% Load Pretrained Model
% Load the pretrained Complex YOLO v4 detector
modelName = "tiny-yolov4-coco";
modelPath = fullfile('models', 'complex-yolov4', 'tiny-complex-yolov4.mat');

if exist(modelPath, 'file')
    fprintf('Loading pretrained model from: %s\n', modelPath);
    detector = load(modelPath);
    detector = detector.detector;
else
    error('Pretrained model not found. Please ensure the model file exists at: %s', modelPath);
end

%% Define Grid Parameters for BEV Conversion
% These parameters determine how the point cloud is converted to BEV image
xMin = -25.0;     % Minimum X coordinate (meters)
xMax = 25.0;      % Maximum X coordinate (meters)
yMin = 0.0;       % Minimum Y coordinate (meters)
yMax = 50.0;      % Maximum Y coordinate (meters)
zMin = -7.0;      % Minimum Z coordinate (meters)
zMax = 15.0;      % Maximum Z coordinate (meters)

% BEV image dimensions
bevHeight = 608;
bevWidth = 608;

% Calculate grid resolution
gridW = (yMax - yMin) / bevWidth;
gridH = (xMax - xMin) / bevHeight;

% Grid parameters for BEV conversion
gridParams = {{xMin, xMax, yMin, yMax, zMin, zMax}, {bevWidth, bevHeight}, {gridW, gridH}};

%% Load and Preprocess Point Cloud Data
% Load the custom point cloud
pointCloudPath = fullfile('data', 'frame_000001_pointcloud_sdk.ply');
fprintf('Loading point cloud from: %s\n', pointCloudPath);

if exist(pointCloudPath, 'file')
    % Read the PLY file manually to get reflectivity
    fid = fopen(pointCloudPath, 'r');
    line = fgetl(fid);
    num_points = 0;
    while ~strcmp(line, 'end_header')
        if startsWith(line, 'element vertex')
            parts = strsplit(line, ' ');
            num_points = str2double(parts{3});
        end
        line = fgetl(fid);
    end
    
    data = textscan(fid, '%f %f %f %f %f', num_points);
    fclose(fid);
    
    location = [data{1}, data{2}, data{3}];
    reflectivity = data{4};
    
    ptCloud = pointCloud(location, 'Intensity', reflectivity);
    
    fprintf('Point cloud loaded successfully. Number of points: %d\n', ptCloud.Count);
    
    % Display point cloud properties
    fprintf('Point cloud properties:\n');
    
    % Check for location data
    hasLoc = isfield(ptCloud, 'Location') && ~isempty(ptCloud.Location);
    fprintf('  - Has location data: %s\n', string(hasLoc));
    
    % Check for intensity data
    hasInt = isfield(ptCloud, 'Intensity') && ~isempty(ptCloud.Intensity);
    fprintf('  - Has intensity data: %s\n', string(hasInt));
    
    % Check for color data
    hasCol = isfield(ptCloud, 'Color') && ~isempty(ptCloud.Color);
    fprintf('  - Has color data: %s\n', string(hasCol));
    
    % Check for normal data
    hasNorm = isfield(ptCloud, 'Normal') && ~isempty(ptCloud.Normal);
    fprintf('  - Has normal data: %s\n', string(hasNorm));
    
    % Display all available fields in the point cloud
    fprintf('  - Available fields: %s\n', strjoin(fieldnames(ptCloud), ', '));
    
    if hasLoc
        loc = ptCloud.Location;
        fprintf('  - Location range: X[%.2f, %.2f], Y[%.2f, %.2f], Z[%.2f, %.2f]\n', ...
                min(loc(:,1)), max(loc(:,1)), min(loc(:,2)), max(loc(:,2)), ...
                min(loc(:,3)), max(loc(:,3)));
    end
else
    error('Point cloud file not found at: %s', pointCloudPath);
end

% Display original point cloud
figure('Name', 'Original Point Cloud', 'Position', [100, 100, 800, 600]);
pcshow(ptCloud.Location);
title('Original Point Cloud');
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
set(gca, 'XLim', [-50 50], 'YLim', [-40 40], 'ZLim', [-10 20]);

%% Convert Point Cloud to Bird's Eye View (BEV) Image
fprintf('Converting point cloud to Bird Eye View image...\n');

% Use the same preprocessing function as in the original example
[bevImage, ptCloudCropped] = preprocessPointCloudToBEV(ptCloud, gridParams);

% Display BEV image
figure('Name', 'Bird Eye View Image', 'Position', [200, 200, 600, 600]);
imshow(bevImage);
title('Bird Eye View Image (R: Density, G: Height, B: Intensity)');

%% Run Object Detection
fprintf('Running object detection...\n');

% Preprocess the BEV image for the network (resize to 608x608 and normalize)
networkInputSize = [608 608 3];
bevImageResized = imresize(bevImage, networkInputSize(1:2));
bevImageNormalized = im2single(bevImageResized);

% Run detection
[bboxes, scores, labels] = detect(detector, bevImageNormalized);

% Filter detections by confidence threshold
confidenceThreshold = 0.01;
validDetections = scores >= confidenceThreshold;
bboxes = bboxes(validDetections, :);
scores = scores(validDetections);
labels = labels(validDetections);

fprintf('Found %d detections above confidence threshold %.2f\n', length(scores), confidenceThreshold);

%% Display Detection Results on BEV Image
figure('Name', 'Detection Results on BEV Image', 'Position', [300, 300, 600, 600]);
imshow(bevImageResized);
title(sprintf('Detection Results (Confidence >= %.2f)', confidenceThreshold));

% Display bounding boxes with different colors for each class
if ~isempty(bboxes)
    hold on;
    for i = 1:size(bboxes, 1)
        score = scores(i);
        label = labels(i);
        
        % Choose color based on class
        if strcmp(label, 'Car')
            color = 'green';
        elseif strcmp(label, 'Truck')
            color = 'magenta';
        elseif strcmp(label, 'Pedestrain')
            color = 'yellow';
        else
            color = 'red';
        end
        
        % Draw oriented bounding box
        drawOrientedBoundingBox(bboxes(i,:), color);
        
        % Add label and score
        bbox = bboxes(i, 1:4);
        text(bbox(1), bbox(2) - 5, sprintf('%s: %.2f', label, score), ...
             'Color', color, 'FontSize', 10, 'FontWeight', 'bold');
    end
    hold off;
else
    text(304, 304, 'No detections found', 'HorizontalAlignment', 'center', ...
         'FontSize', 14, 'Color', 'red');
end

% Save the BEV image with detections
bevFig = findobj('Type', 'Figure', 'Name', 'Detection Results on BEV Image');
if ~isempty(bevFig)
    saveas(bevFig, fullfile(resultsDir, 'bev_detections.png'));
end

%% Transfer Detection Results to 3D Point Cloud
if ~isempty(bboxes)
    fprintf('Transferring detection results to 3D point cloud...\n');
    
    % Use the transfer function to convert 2D detections to 3D bounding boxes
    [ptCloudOut, bboxCuboid] = transferDetectionToPointCloud(bboxes, gridParams, ptCloudCropped);
    
    % Display 3D detection results
    figure('Name', '3D Detection Results', 'Position', [400, 400, 800, 600]);
    pcshow(ptCloudOut.Location);
    title('3D Detection Results on Point Cloud');
    xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
    
    % Display 3D bounding boxes
    hold on;
    for i = 1:size(bboxCuboid, 1)
        cuboid = bboxCuboid(i, :);
        label = labels(i);
        
        % Choose color based on class
        if strcmp(label, 'Car')
            color = 'green';
        elseif strcmp(label, 'Truck')
            color = 'magenta';
        elseif strcmp(label, 'Pedestrain')
            color = 'yellow';
        else
            color = 'red';
        end
        
        % Draw 3D bounding box (simplified representation)
        drawCuboid(cuboid, color);
    end
    hold off;
    
    % Set appropriate view
    set(gca, 'XLim', [xMin xMax], 'YLim', [yMin yMax], 'ZLim', [zMin zMax]);
    view(3);
else
    fprintf('No detections to transfer to 3D point cloud.\n');
end

if ~isempty(bboxes)
    % Save the 3D point cloud with detections
    pcwrite(ptCloudOut, fullfile(resultsDir, 'pointcloud_with_detections.ply'));

    % Save the 3D detection figure
    pcFig = findobj('Type', 'Figure', 'Name', '3D Detection Results');
    if ~isempty(pcFig)
        saveas(pcFig, fullfile(resultsDir, '3d_detections.png'));
    end
end

%% Summary
summaryFile = fopen(fullfile(resultsDir, 'detection_summary.txt'), 'w');

fprintf(summaryFile, '=== Detection Summary ===\n');
fprintf(summaryFile, 'Total detections found: %d\n', length(scores));
if ~isempty(scores)
    fprintf(summaryFile, 'Confidence scores: %.3f - %.3f\n', min(scores), max(scores));
    fprintf(summaryFile, 'Detected classes: %s\n', strjoin(cellstr(unique(labels)), ', '));
end
fprintf(summaryFile, 'Processing complete!\n');

fclose(summaryFile);

% Also print to console
fprintf('\n=== Detection Summary ===\n');
fprintf('Total detections found: %d\n', length(scores));
if ~isempty(scores)
    fprintf('Confidence scores: %.3f - %.3f\n', min(scores), max(scores));
    fprintf('Detected classes: %s\n', strjoin(cellstr(unique(labels)), ', '));
end
fprintf('Processing complete!\n');

%% Helper Functions

function [imageMap, ptCldOut] = preprocessPointCloudToBEV(ptCld, gridParams)
% Convert point cloud to Bird Eye View image
% Based on the preprocess function from transformPCtoBEV.m

    pcRange = [gridParams{1,1}{1} gridParams{1,1}{2} gridParams{1,1}{3} ...
               gridParams{1,1}{4} gridParams{1,1}{5} gridParams{1,1}{6}]; 

    indices = findPointsInROI(ptCld, pcRange);
    ptCldOut = select(ptCld, indices);
    
    fprintf('  - Points in ROI: %d (out of %d total)\n', ptCldOut.Count, ptCld.Count);
    fprintf('  - Available fields in cropped point cloud: %s\n', strjoin(fieldnames(ptCldOut), ', '));
    
    bevHeight = gridParams{1,2}{2};
    bevWidth = gridParams{1,2}{1};
    
    % Find grid resolution
    gridH = gridParams{1,3}{2};
    gridW = gridParams{1,3}{1};
    
    loc = ptCldOut.Location;
    
    % Check for intensity data in order of preference
    if isprop(ptCldOut, 'Intensity') && ~isempty(ptCldOut.Intensity)
        intensity = ptCldOut.Intensity;
        intensity = normalize(intensity, 'range');
        fprintf('  - Using standard intensity data from point cloud\n');
    elseif isprop(ptCldOut, 'Reflectivity')
        intensity = ptCldOut.Reflectivity;
        intensity = normalize(intensity, 'range');
        fprintf('  - Using reflectivity data as intensity (excellent choice for object detection)\n');
    elseif isprop(ptCldOut, 'NearIR')
        intensity = ptCldOut.NearIR;
        intensity = normalize(intensity, 'range');
        fprintf('  - Using near_ir data as intensity\n');
    else
        % Last resort: use height as intensity (not ideal but better than nothing)
        intensity = normalize(loc(:,3), 'range');
        fprintf('  - WARNING: No suitable intensity data found, using height as intensity (not recommended)\n');
    end
    
    % Find the grid each point falls into
    loc(:,1) = int32(floor(loc(:,1)/gridH) + bevHeight/2) + 1;
    loc(:,2) = int32(floor(loc(:,2)/gridW)) + 1;
    
    % Normalize the height
    loc(:,3) = loc(:,3) - min(loc(:,3));
    loc(:,3) = loc(:,3) / (pcRange(6) - pcRange(5));
    
    % Sort the points based on height
    [~, I] = sortrows(loc, [1, 2, -3]);
    locMod = loc(I, :);
    intensityMod = intensity(I, :);
    
    % Initialize height and intensity map
    heightMap = zeros(bevHeight, bevWidth);
    intensityMap = zeros(bevHeight, bevWidth);
    
    locMod(:,1) = min(locMod(:,1), bevHeight);
    locMod(:,2) = min(locMod(:,2), bevHeight);
    
    % Find the unique indices having max height
    mapIndices = sub2ind([bevHeight, bevWidth], locMod(:,1), locMod(:,2));
    [~, idx] = unique(mapIndices, "rows", "first");
    
    binc = 1:bevWidth*bevHeight;
    counts = hist(mapIndices, binc);
    
    normalizedCounts = min(1.0, log(counts + 1) / log(64));
    
    for i = 1:size(idx,1)
        heightMap(mapIndices(idx(i))) = locMod(idx(i), 3);
        intensityMap(mapIndices(idx(i))) = intensityMod(idx(i), 1);
    end
    
    densityMap = reshape(normalizedCounts, [bevHeight, bevWidth]);
    
    imageMap = zeros(bevHeight, bevWidth, 3);
    imageMap(:,:,1) = densityMap;       % R channel
    imageMap(:,:,2) = heightMap;        % G channel
    imageMap(:,:,3) = intensityMap;     % B channel
end

function [ptCldOut, bboxCuboid] = transferDetectionToPointCloud(bboxes, gridParams, ptCld)
% Transfer 2D detection results to 3D point cloud coordinates
% Based on the transferbboxToPointCloud.m function

    % Crop the point cloud
    pcRange = [gridParams{1,1}{1} gridParams{1,1}{2} gridParams{1,1}{3} ...
               gridParams{1,1}{4} gridParams{1,1}{5} gridParams{1,1}{6}]; 

    indices = findPointsInROI(ptCld, pcRange);
    ptCldOut = select(ptCld, indices);

    % Calculate the height of the ground plane
    groundPtsIdx = segmentGroundSMRF(ptCldOut, 3, 'MaxWindowRadius', 5, ...
                                   'ElevationThreshold', 0.4, 'ElevationScale', 0.25);
    loc = ptCldOut.Location;
    groundHeight = mean(loc(groundPtsIdx, 3));
    
    % Assume height of objects to be a constant based on input data
    objectHeight = 1.56;
    
    % Transfer Labels back to the point cloud
    bboxCuboid = zeros(size(bboxes,1), 9);
    bboxCuboid(:,1) = (bboxes(:,2) - 1 - gridParams{1,2}{2}/2) * gridParams{1,3}{2};
    bboxCuboid(:,2) = (bboxes(:,1) - 1) * gridParams{1,3}{1};
    bboxCuboid(:,4) = bboxes(:,4) * gridParams{1,3}{2};
    bboxCuboid(:,5) = bboxes(:,3) * gridParams{1,3}{1};
    bboxCuboid(:,9) = -bboxes(:,5);
    
    bboxCuboid(:,6) = objectHeight;
    bboxCuboid(:,3) = groundHeight + (objectHeight/2);
end

function drawCuboid(cuboid, color)
% Draw a 3D cuboid bounding box
% cuboid format: [x, y, z, length, width, height, roll, pitch, yaw]

    x = cuboid(1);
    y = cuboid(2);
    z = cuboid(3);
    l = cuboid(4);
    w = cuboid(5);
    h = cuboid(6);
    yaw = cuboid(9);
    
    % Create a rotation matrix for yaw
    R = [cos(yaw) -sin(yaw) 0;
         sin(yaw)  cos(yaw) 0;
         0         0        1];

    % Define the 8 corners of the cuboid at the origin
    corners = [
        -l/2, -w/2, -h/2;
         l/2, -w/2, -h/2;
         l/2,  w/2, -h/2;
        -l/2,  w/2, -h/2;
        -l/2, -w/2,  h/2;
         l/2, -w/2,  h/2;
         l/2,  w/2,  h/2;
        -l/2,  w/2,  h/2
    ];
    
    % Rotate and translate the corners
    rotated_corners = corners * R';
    translated_corners = rotated_corners + [x, y, z];

    % Define the 12 edges of the cuboid
    edges = [
        1,2; 2,3; 3,4; 4,1;  % bottom face
        5,6; 6,7; 7,8; 8,5;  % top face
        1,5; 2,6; 3,7; 4,8   % vertical edges
    ];
    
    % Draw the edges
    for i = 1:size(edges, 1)
        start = translated_corners(edges(i,1), :);
        finish = translated_corners(edges(i,2), :);
        plot3([start(1), finish(1)], [start(2), finish(2)], [start(3), finish(3)], ...
              'Color', color, 'LineWidth', 2);
    end
end

function drawOrientedBoundingBox(bbox, color)
    % bbox is [x, y, width, height, angle]
    x = bbox(1);
    y = bbox(2);
    w = bbox(3);
    h = bbox(4);
    angle = bbox(5);

    % Create a rotation matrix
    R = [cos(angle) -sin(angle); sin(angle) cos(angle)];

    % Define the corners of the rectangle at the origin
    corners = [-w/2 -h/2; w/2 -h/2; w/2 h/2; -w/2 h/2];

    % Rotate and translate the corners
    rotated_corners = corners * R';
    translated_corners = rotated_corners + [x, y];

    % Close the loop
    plot_corners = [translated_corners; translated_corners(1,:)];

    % Plot the rotated rectangle
    plot(plot_corners(:,1), plot_corners(:,2), 'Color', color, 'LineWidth', 2);
end
