clear, close all

%load Indian_pines_gt.mat
hcube = hypercube("indian_pines.dat");

gtLabel = load("indian_pines_gt.mat");
gtLabel = gtLabel.indian_pines_gt;
gtforeground = gtLabel > 0;
gtbackground = gtLabel ==0;
numClasses = 2;

band = [104:108 150:163 220]; % Water absorption bands
newhcube = removeBands(hcube,BandNumber=band);

hsData = newhcube.DataCube;
[M,N,C] = size(hsData);
hsDataFiltered = zeros(size(hsData));
for band = 1:C
    bandImage = hsData(:,:,band); 
    bandImageFiltered = imgaussfilt(bandImage,2); 
    bandImageGray = mat2gray(bandImageFiltered);
    hsDataFiltered(:,:,band) = uint8(bandImageGray*255);
end

DataVector = reshape(hsDataFiltered,[M*N C]);
gtVector = gtforeground(:);

per = 0.3; % Training percentage
seed = 103;
rng(seed);
%{
customtestset = zeros(length(gtVector), 1);
testsize = int64(length(gtVector)*(1-per));
customtestset(length(gtVector)-testsize:length(gtVector)) = 1;
customtestset = logical(customtestset);
%}
%cv = cvpartition("CustomPartition", customtestset);
cv = cvpartition(length(gtVector),"Holdout",1-per);
learner1 = "svm";
learner2 = "knn";
learner3 = "tree";
learner4 = "RF";

[predLabels1, acc1] = model(DataVector, gtforeground, gtVector, learner1, cv);
[predLabels2, acc2] = model(DataVector, gtforeground, gtVector, learner2, cv);
%[predLabels3, acc3] = model(DataVector, gtforeground, gtVector, learner3, cv);

RFMdl = TreeBagger(100, DataVector(cv.training,:), gtVector(cv.training,:));
MdlLabelOut = predict(RFMdl, DataVector(cv.test,:));
MdlLabelOut = strcmp(MdlLabelOut, '1');

acc4 = sum(MdlLabelOut == gtVector(cv.test))/numel(cv.test);
fprintf("Overall Classification Accuracy with RF = %s %% \n", num2str(acc4.*100))

%predLabels4 = gtforeground;
predLabels4 = false(145,145);
predLabels4(cv.test) = MdlLabelOut;
predLabels4(cv.training) = gtforeground(cv.training);

%{
dimReduction = 30;
imageData = hyperpca(newhcube,dimReduction);

sd = std(imageData,[],3);
imageData = imageData./sd;

CNNcrop = 1:75;
imageData = imageData(CNNcrop, CNNcrop, :);

windowSize = 25;
inputSize = [windowSize windowSize dimReduction];
[allPatches,allLabels] = createImagePatchesFromHypercube(imageData,gtforeground,windowSize);

indianPineDataTransposed = permute(allPatches,[2 3 4 1]);
dsAllPatches = augmentedImageDatastore(inputSize,indianPineDataTransposed,allLabels);
allLabels = categorical(allLabels);
numCubes = size(allPatches,1);


[trainingIdx,valIdx,testIdx] = dividerand(numCubes,0.3,0,0.7);
dataInputTrain = allPatches(trainingIdx,:,:,:);
dataLabelTrain = allLabels(trainingIdx,1);
dataInputTest = allPatches(testIdx,:,:,:);
dataLabelTest = allLabels(testIdx,1);

dataInputTransposeTrain = permute(dataInputTrain,[2 3 4 1]); 
dataInputTransposeTest = permute(dataInputTest,[2 3 4 1]);

dsTrain = augmentedImageDatastore(inputSize,dataInputTransposeTrain,dataLabelTrain);
dsTest = augmentedImageDatastore(inputSize,dataInputTransposeTest,dataLabelTest);
%}

%{
croppedhs = hsDataFiltered(30:114, 25:94, :);
DataVector = reshape(croppedhs,[70*85 C]);
%DataVector = DataVector(30:114, 25:94, :);
gtVector = gtforeground(30:114, 25:94);
gtVector = gtVector(:);

num_bands = size(DataVector, 2);
num_pixs = size(DataVector, 1);

layers = [
    sequenceInputLayer([num_bands 1])
    convolution1dLayer(5, 40, Padding="causal")
    reluLayer
    layerNormalizationLayer
    convolution1dLayer(5,80,Padding="causal")
    reluLayer
    maxPooling1dLayer(3, Stride=2)
    fullyConnectedLayer(2)
    softmaxLayer];
options = trainingOptions("adam", ...
    Metrics="accuracy", ...
    InitialLearnRate=0.01, ...
    MaxEpochs=30, ...
    Plots="training-progress", ...
    VerboseFrequency=10);
lossFcn = "binary-crossentropy";
XTrain = reshape(DataVector, [num_bands, 1, num_pixs]);
YTrain = zeros(num_pixs, 2);
YTrain(:,1) = gtVector;
YTrain(:,2) = ~gtVector;

net = trainnet(XTrain,YTrain, layers, lossFcn,options);
scores = predict(net, XTrain);
%}

%scores = minibatchpredict(net,dsTest);
%predictionTest = scores2label(scores,categories(dataLabelTest));

%accuracy = sum(predictionTest == dataLabelTest)/numel(dataLabelTest);
%disp("Accuracy of the test data = "+accuracy)

%predScores = minibatchpredict(net,dsAllPatches);
%prediction = scores2label(predScores,categories(dataLabelTest));
%prediction = double(prediction);

%{
[m,n,d] = size(imageData);
indianPinesPrediction = reshape(prediction,[n m]);
indianPinesPrediction = indianPinesPrediction';

predLabels5 = indianPinesPrediction;
%}

%predLabels5 = gtforeground;
%predLabels5(testIdx) = prediction;

cmap = parula(numClasses);
figure
montage({gtforeground,predLabels1, predLabels2, predLabels4},cmap,Size=[1 4],BorderSize=10)
title('Ground Truth Partition | ' + learner1 + ' ' + acc1.*100 +  '% | ' + ...
    learner2 + ' ' + acc2.*100 + '% | ' + ...
    learner4 + ' ' + acc4.*100 + '%');

%figure
%montage({gtforeground(CNNcrop, CNNcrop), predLabels5}, cmap, size=[1 2],BorderSize=10)
%title(['Ground Truth Partition | 2DCNN ', num2str(accuracy), '%']);

% Specify the intensity limits for the colorbar
%minR = min(min(gtLabel(:)),min(predLabels1(:)));
%maxR = max(max(gtLabel(:)),max(predLabels1(:)));
%clim([minR maxR])
colorbar