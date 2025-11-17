function [pred_fg, acc] = segment_bg(gtLabel, hcube, learner)

gtforeground = gtLabel > 0;

hsData = hcube.DataCube;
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

if learner == "RF"
    RFMdl = TreeBagger(100, DataVector(cv.training,:), gtVector(cv.training,:));
    MdlLabelOut = predict(RFMdl, DataVector(cv.test,:));
    MdlLabelOut = strcmp(MdlLabelOut, '1');
    pred_fg = false(145,145);
    pred_fg(cv.test) = MdlLabelOut;
    pred_fg(cv.training) = gtforeground(cv.training);
    acc = sum(MdlLabelOut == gtVector(cv.test))/numel(cv.test);
else
    [pred_fg, acc] = model(DataVector, gtforeground, gtVector, learner, cv);
end

end