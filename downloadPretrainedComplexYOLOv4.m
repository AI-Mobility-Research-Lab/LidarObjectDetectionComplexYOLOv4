function detector = downloadPretrainedComplexYOLOv4(modelName)
% The downloadPretrainedYOLOv4 function downloads a Complex YOLO v4 network 
% pretrained on Pandaset dataset.
%
% Copyright 2021-23 The MathWorks, Inc.

supportedNetworks = ["csp-darknet53-coco", "tiny-yolov4-coco"];
validatestring(modelName, supportedNetworks);

if modelName == "csp-darknet53-coco"
    mdlName = 'cspdarknet-complex-yolov4';
elseif modelName == "tiny-yolov4-coco"
    mdlName = 'tiny-complex-yolov4';
end

% Download the pretrained model.
dataPath = 'models';
filename = matlab.internal.examples.downloadSupportFile('lidar','data/complex-yolov4.zip');
unzip(filename,dataPath);

% Extract the model.
netFileFullPath = fullfile(dataPath,'complex-yolov4',[mdlName '.mat']);
if ~exist(netFileFullPath,'file')
    netFileZipPath = fullfile(dataPath,'complex-yolov4','models',[mdlName '.zip']);
    unzip(netFileZipPath,fullfile(dataPath,'complex-yolov4','models'));
    mdl = load(netFileFullPath);
else
    mdl = load(netFileFullPath);
end

detector = mdl.detector;

end