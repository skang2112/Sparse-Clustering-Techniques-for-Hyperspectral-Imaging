clear, close all

%seed = 0;
%rng(seed);

load Indian_pines_gt.mat %found in a different source than the dataset,
%which didn't include the ground truth
%load PaviaU_gt.mat

% Load Indian pines dataset - .dat and .hdr to be able to use hypercube,
%.mat doesn't work (?)

rawhcube = hypercube("indian_pines.dat");
%rawhcube = hypercube("paviaU.dat");
fprintf("Size of hcube: %s \n", num2str(size(rawhcube.DataCube)));

%band = [104:108 150:163 220]; % Water absorption bands
%rawhcube = removeBands(rawhcube,BandNumber=band);
full_bands = size(rawhcube.DataCube,3);

% Crop to a subimage of 85x70, as in paper

rowcrop = 30:114;%30:114;
colcrop = 25:94;%25:94;
[croppedhcube, croppedgt] = crop_hcube(rowcrop, colcrop, rawhcube, indian_pines_gt);
%[croppedhcube, croppedgt] = crop_hcube(rowcrop, colcrop, rawhcube, paviaU_gt);
croppedgt = double(croppedgt);

% Map the classes to be consecutive numbers for better visualisation during
% plotting
classes = unique(croppedgt);
for i = 1:size(classes)-1
    class_i = croppedgt==classes(i+1);
    croppedgt(class_i) = i;
end

% Background filtering - thresholding

%croppedhcube = backgroundFilter(croppedhcube, 5);
% Create map to try and filter out background
%{
intensityMap = croppedhcube.DataCube(:, :, 186);
intensityThreshold = 1000;

band = [104:108 150:163 220]; % Water absorption bands
newhcube = removeBands(croppedhcube,BandNumber=band);

gtmask = croppedgt > 0;
maskedhcube = croppedhcube;
maskedhcube.DataCube = maskedhcube.DataCube(gtmask);
%}

% Background filtering - model

%learner = "knn"; %choose from "svm", "knn", "tree", or "RF"
%[bgpartition, partitionacc] = segment_bg(indian_pines_gt, rawhcube, learner);

% Apply PCA

tic

numBands = 50;
hcube = PCA_hcube(croppedhcube, numBands);
%hcube = croppedhcube; %if no DR
dataCube = hcube.DataCube;
%dataCube = hyperpca(croppedhcube, numBands);

% Reshape to 2D matrix

[rows, cols, bands] = size(dataCube);
X = reshape(dataCube, rows*cols, bands)';  %[bands, rows*cols]

% Remove background pixels (for a perfect foreground/background split, but
% renders method not fully unsupervised


backgroundpix = croppedgt==0;
nobgcroppedgt = croppedgt(croppedgt>0);
rebackgroundpix = reshape(backgroundpix, rows*cols, 1);
X = X(:, ~rebackgroundpix);

%{
bgpartition = bgpartition(rowcrop, colcrop);
backgroundpix = bgpartition == 0;
rebackgroundpix = reshape(backgroundpix, rows*cols, 1);
nobgcroppedgt = croppedgt(~backgroundpix);
X = X(:, ~rebackgroundpix);
%}

% SSC Algorithm Parameters

alpha = 20;
r = 0;
affine = false;
outlier = true;
rho = 1; %1 by default

% Run SSC 
[accs, overall_acc, CMat, C, grps] = SSC(X, r, affine, alpha, outlier, rho, nobgcroppedgt);
res = zeros(rows, cols);
res(~backgroundpix) = grps;

% 3-D EPF

[len, empt] = size(C);
nearestsquare = ceil(sqrt(len));
C_full = zeros(nearestsquare^2, nearestsquare^2);

C_full(1:len, 1:len) = C;

C_3D = reshape(C_full, [nearestsquare, nearestsquare, nearestsquare^2]);
guidance = croppedhcube.DataCube;
guidance = reshape(guidance, [rows*cols, full_bands]);

guidance = guidance(~rebackgroundpix, :); 

[mappedA, mapping] = pca_custom(guidance, 3); %1 for grayscale, 3 for rgb

mappedA = mat2gray(mappedA);
new_map = zeros(nearestsquare*nearestsquare, 3);
new_map(1:len, :) = mappedA;

PC = reshape(new_map, [nearestsquare, nearestsquare, 3]);
H = zeros(size(C_3D));

for i = 1:size(C_3D, 3)
    H(:,:,i) = imguidedfilter(C_3D(:,:,i), PC, 'NeighborhoodSize', 50, ...
        'DegreeOfSmoothing', 0.05);
end

n = size(unique(nobgcroppedgt), 1);

H_hat = reshape(H, [nearestsquare^2, nearestsquare^2]);
%H_hat = H_hat(~rebackgroundpix);

HKSym = BuildAdjacency(thrC(H_hat,rho));
EPF_clusters = SpectralClustering(HKSym,n);

EPF_clusters = EPF_clusters(1:len);

EPF_clusters = bestMap(nobgcroppedgt,EPF_clusters);

EPF_res = zeros(rows, cols);
EPF_res(~backgroundpix) = EPF_clusters;

%s = reshape(croppedgt, cols*rows, 1);
%EPF_res_nobg = EPF_res(EPF_res ~= 0);
confmat = confusionmat(nobgcroppedgt, EPF_clusters);
%confmat = confmat(2:end, 2:end);
accs_EPF = diag(confmat) ./ sum(confmat, 2);
overall_acc_EPF = mean(accs_EPF);

kappa = cohenskappa(nobgcroppedgt, grps);
kappa_EPF = cohenskappa(nobgcroppedgt, EPF_clusters);

elapsedTime = toc;

% Save results
%save SSC_Hyperspectral.mat missrate C alpha

% Display results

fprintf("OA SSC: %s, OA EPF: %s, elapsed time: %s \n", ...
    num2str(overall_acc), num2str(overall_acc_EPF), num2str(elapsedTime));
fprintf("Kappa SSC: %s, Kappa EPF: %s \n", num2str(kappa), num2str(kappa_EPF));

tlo = tiledlayout(1,4);
%tlo = tiledlayout(1,2);
h(1) = nexttile(tlo);
imagesc(croppedgt);
title('Ground truth');

h(2) = nexttile(tlo);
imagesc(res);
title('SSC');

h(3) = nexttile(tlo);
imagesc(EPF_res);
title('EPF');

h(4) = nexttile(tlo);
model_croppedgt = zeros(size(croppedgt));
model_croppedgt(~backgroundpix) = nobgcroppedgt;
imagesc(model_croppedgt);
title('Predicted GT');
