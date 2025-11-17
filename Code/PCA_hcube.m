function PCAhcube = PCA_hcube(hcube, numBands)

numEndmembers = countEndmembersHFC(hcube);
fprintf("End members : %d \n", numEndmembers);
endmembers = fippi(hcube, numEndmembers);
fprintf("Number of bands: %d \n", numBands);
PCAhcube = selectBands(hcube,endmembers,"NumberOfBands",numBands);
fprintf("Size of final hcube: %s \n", num2str(size(PCAhcube.DataCube)));

end