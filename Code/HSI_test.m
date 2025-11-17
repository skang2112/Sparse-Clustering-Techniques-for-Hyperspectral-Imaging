clear, close all

load Indian_pines_gt.mat %found in a different source than the dataset,
%which didn't include the ground truth

% Load Indian pines dataset

rawhcube = hypercube("indian_pines.dat");
fprintf("Size of hcube: %s \n", num2str(size(rawhcube.DataCube)));

% Crop to a subimage of 85x70, as in paper

rowcrop = 30:114;%30:114;
colcrop = 25:94;%25:94;
[croppedhcube, croppedgt] = crop_hcube(rowcrop, colcrop, rawhcube, indian_pines_gt);

% Map the classes to be consecutive numbers for better visualisation during
% plotting
classes = unique(croppedgt);
for i = 1:size(classes)-1
    class_i = croppedgt==classes(i+1);
    croppedgt(class_i) = i;
end

% Apply PCA
numBands = 50;
%hcube = PCA_hcube(croppedhcube, numBands);
%hcube = croppedhcube; %if no DR
%dataCube = hcube.DataCube;
dataCube = hyperpca(croppedhcube, numBands);

% Reshape to 2D matrix
[rows, cols, bands] = size(dataCube);
X = reshape(dataCube, rows*cols, bands)';  %[bands, rows*cols]

% SSC Algorithm Parameters

alpha = 20;
r = 0;
affine = false;
outlier = true;
rho = 1;

% Run SSC 
[accs, overall_acc, CMat, C, grps] = SSC(X, r, affine, alpha, outlier, rho, croppedgt);
res = reshape(grps, rows, cols);

% 3-D EPF

C_3D = reshape(C, [rows, cols, rows*cols]);
guidance = croppedhcube.DataCube;
guidance = reshape(guidance, [rows*cols, 220]);

%guidance = mat2gray(guidance);
[mappedA, mapping] = pca_custom(guidance, 3); %1 for grayscale, 3 for rgb

mappedA = mat2gray(mappedA);
PC = reshape(mappedA, [rows, cols, 3]);
%PC = reshape(score, [rows, cols, 1]);

H = zeros(size(C_3D));

for i = 1:size(C_3D, 3)
    H(:,:,i) = imguidedfilter(C_3D(:,:,i), PC, 'NeighborhoodSize', 60, ...
        'DegreeOfSmoothing', 0.001);
end

n = size(unique(croppedgt), 1);

H_hat = reshape(H, [rows*cols, rows*cols]);

HKSym = BuildAdjacency(thrC(H_hat,rho));
EPF_clusters = SpectralClustering(HKSym,n); 

EPF_clusters = bestMap(croppedgt,EPF_clusters);
s = reshape(croppedgt, size(grps));
confmat = confusionmat(s,EPF_clusters);
accs_EPF = diag(confmat) ./ sum(confmat, 2);
overall_acc_EPF = mean(accs_EPF);
EPF_res = reshape(EPF_clusters, [rows, cols]);

kappa = cohenskappa(s, reshape(res, size(grps)));
kappa_EPF = cohenskappa(s, reshape(EPF_res, size(grps)));

% Save results
%save SSC_Hyperspectral.mat accs overall_acc C alpha

% Display results

tlo = tiledlayout(1,3);
%tlo = tiledlayout(1,2);
h(1) = nexttile(tlo);
imagesc(croppedgt);
title('Ground truth');

h(2) = nexttile(tlo);
imagesc(res);
title('SSC');
colorbar;

h(3) = nexttile(tlo);
imagesc(EPF_res);
title('EPF');
