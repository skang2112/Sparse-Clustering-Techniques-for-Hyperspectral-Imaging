clear, close all

%seed = 0;
%rng(seed);

load Indian_pines_gt.mat %found in a different source than the dataset,
%which didn't include the ground truth

% Load Indian pines dataset - .dat and .hdr to be able to use hypercube,
%.mat doesn't work (?)

rawhcube = hypercube("indian_pines.dat");
fprintf("Size of hcube: %s \n", num2str(size(rawhcube.DataCube)));

band = [104:108 150:163 220]; % Water absorption bands
rawhcube = removeBands(rawhcube,BandNumber=band);
full_bands = size(rawhcube.DataCube,3);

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

% Background filtering

%croppedhcube = backgroundFilter(croppedhcube, 5);
%hyperspectralViewer(foregroundImage);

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

% Apply PCA

tic

numBands = 50;
hcube = PCA_hcube(croppedhcube, numBands);
%hcube = croppedhcube;
% Reshape to 2D matrix

[rows, cols, bands] = size(hcube.DataCube);
X = reshape(hcube.DataCube, rows*cols, bands)';  %[bands, rows*cols]

% Remove background pixels (for a perfect foreground/background split, but
% renders method not fully unsupervised


backgroundpix = croppedgt==0;
nobgcroppedgt = croppedgt(croppedgt>0);
rebackgroundpix = reshape(backgroundpix, rows*cols, 1);
X = X(:, ~rebackgroundpix);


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

neighbourhood_sizes = [5, 10, 20, 40, 60];
%neighbourhood_sizes = [1, 3, 4, 5, 8];

smoothing_degrees = [0.001, 0.005, 0.01, 0.05, 0.1];

hyperparam_accs = zeros(5,5);
hyperparam_kappas = zeros(5,5);

for k=1:length(neighbourhood_sizes)
    for l=1:length(smoothing_degrees)
        neigh_size = neighbourhood_sizes(k);
        smooth_deg = smoothing_degrees(l);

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
            H(:,:,i) = imguidedfilter(C_3D(:,:,i), PC, 'NeighborhoodSize', ...
                neigh_size, 'DegreeOfSmoothing', smooth_deg);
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
        
        s = reshape(croppedgt, cols*rows, 1);
        EPF_res_nobg = EPF_res(EPF_res ~= 0);
        confmat = confusionmat(nobgcroppedgt, EPF_res_nobg);
        accs_EPF = diag(confmat) ./ sum(confmat, 2);
        overall_acc_EPF = mean(accs_EPF);
        
        kappa_EPF = cohenskappa(nobgcroppedgt, EPF_res_nobg);

        hyperparam_accs(k, l) = overall_acc_EPF;
        hyperparam_kappas(k, l) = kappa_EPF;

        fprintf("Neighbourhood size = %s, degree of smoothing = %s. OA: %s, Kappa: %s \n", ...
        num2str(neigh_size), num2str(smooth_deg), num2str(overall_acc_EPF), num2str(kappa_EPF));
    end
end

kappa = cohenskappa(nobgcroppedgt, grps);

% Save results
%save SSC_Hyperspectral.mat missrate C alpha

% Display results

%fprintf("OA SSC: %s, OA EPF: %s, elapsed time: %s \n", ...
    %num2str(overall_acc), num2str(overall_acc_EPF), num2str(elapsedTime));
%fprintf("Kappa SSC: %s, Kappa EPF: %s \n", num2str(kappa), num2str(kappa_EPF));

tlo = tiledlayout(1,3);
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
