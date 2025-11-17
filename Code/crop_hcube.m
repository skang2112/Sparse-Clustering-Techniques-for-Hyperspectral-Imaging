function [croppedhcube, croppedgt] = crop_hcube(rowcrop, colcrop, hcube, gt)

croppedhcube = cropData(hcube, rowcrop, colcrop, ':');
croppedgt = gt(rowcrop, colcrop);
fprintf("Size of cropped hcube: %s \n", num2str(size(croppedhcube.DataCube)));
fprintf("Size of cropped ground truth: %s \n", num2str(size(croppedgt)));

end