% This function takes a hypercube and a percentage prc, and returns the
% hypercube obtained after filtering out anomalous pixels with the
% Reed-Xialoli (RX) detector, 

function foregroundhcube = backgroundFilter(hcube, prc)

rxImage = anomalyRX(hcube);
threshold = prctile(rxImage(:), prc);  % Top 100-prc% are anomalies
mask = rxImage > threshold;
newdata = hcube.DataCube .* mask;
foregroundhcube = assignData(hcube, ':', ':', ':', newdata);
end