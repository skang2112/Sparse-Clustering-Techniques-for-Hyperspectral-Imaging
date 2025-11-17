clear, close all

%load Indian_pines_gt.mat
load Salinas_corrected.mat
hcube = hypercube("indian_pines.dat");

band = [104:108 150:163 220]; % Water absorption bands
newhcube = removeBands(hcube,BandNumber=band);

gtLabel_train = load("Salinas_gt.mat");
gtLabel_train = gtLabel_train.salinas_gt;
gtforeground_train = gtLabel_train > 0;
gtbackground_train = gtLabel_train ==0;

hsData_train = salinas_corrected(:,:,1:200);
[M,N,C] = size(hsData_train);
hsDataFiltered_train = zeros(size(hsData_train));
for band = 1:C
    bandImage = hsData_train(:,:,band); 
    bandImageFiltered = imgaussfilt(bandImage,2); 
    bandImageGray = mat2gray(bandImageFiltered);
    hsDataFiltered_train(:,:,band) = uint8(bandImageGray*255);
end

DataVector_train = reshape(hsDataFiltered_train,[M*N C]);
gtVector_train = gtforeground_train(:);

gtLabel_test = load("indian_pines_gt.mat");
gtLabel_test = gtLabel_test.indian_pines_gt;
gtforeground_test = gtLabel_test > 0;
gtbackground_test = gtLabel_test ==0;
numClasses = 2;

gtpartition = gtforeground_test;

hsData_test = newhcube.DataCube;
[M,N,C] = size(hsData_test);
hsDataFiltered_test = zeros(size(hsData_test));
for band = 1:C
    bandImage = hsData_test(:,:,band); 
    bandImageFiltered = imgaussfilt(bandImage,2); 
    bandImageGray = mat2gray(bandImageFiltered);
    hsDataFiltered_test(:,:,band) = uint8(bandImageGray*255);
end

DataVector_test = reshape(hsDataFiltered_test,[M*N C]);
gtVector_test = gtforeground_test(:);

per = 0.9; % Training percentage
cv = cvpartition(gtVector_train,HoldOut=1-per);
learner1 = "svm";
learner2 = "knn";
learner3 = "tree";

locTrain = gtVector_train(cv.training);

[predLabels1, acc1] = model_alt(DataVector_train, DataVector_test, gtVector_train, gtVector_test, locTrain, gtpartition, learner1);
[predLabels2, acc2] = model_alt(DataVector_train, DataVector_test, gtVector_train, gtVector_test, locTrain, gtpartition, learner2);
[predLabels3, acc3] = model_alt(DataVector_train, DataVector_test, gtVector_train, gtVector_test, locTrain, gtpartition, learner3);

cmap = parula(numClasses);
figure
montage({gtpartition,predLabels1, predLabels2, predLabels3},cmap,Size=[1 4],BorderSize=10)
title('Ground Truth Partition | ' + learner1 + ' ' + acc1.*100 +  '% | ' + ...
    learner2 + ' ' + acc2.*100 + '% | ' + learner3 + ' ' + acc3.*100 + '%')

% Specify the intensity limits for the colorbar
%minR = min(min(gtLabel(:)),min(predLabels1(:)));
%maxR = max(max(gtLabel(:)),max(predLabels1(:)));
%clim([minR maxR])
colorbar