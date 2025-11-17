%--------------------------------------------------------------------------
% This is the function to call the sparse optimization program, to call the 
% spectral clustering algorithm and to compute the clustering error.
% r = projection dimension, if r = 0, then no projection
% affine = use the affine constraint if true
% s = clustering ground-truth
% missrate = clustering error
% CMat = coefficient matrix obtained by SSC
%--------------------------------------------------------------------------
% Copyright @ Ehsan Elhamifar, 2012
%--------------------------------------------------------------------------

function [accs, overall_acc, CMat, C, grps] = SSC(X,r,affine,alpha,outlier,rho,s)

if (nargin < 6)
    rho = 1;
end
if (nargin < 5)
    outlier = false;
end
if (nargin < 4)
    alpha = 20;
end
if (nargin < 3)
    affine = false;
end
if (nargin < 2)
    r = 0;
end

%n = max(s(:,2));
n = size(unique(s), 1);
Xp = DataProjection(X,r);

fprintf('Got here! \n')

if (~outlier)
    fprintf('Got inside the if/else loop \n')
    CMat = admmLasso_mat_func(Xp,affine,alpha);
    C = CMat;
else
    fprintf('Got inside the if/else loop - outlier \n')
    CMat = admmOutlier_mat_func(Xp,affine,alpha);
    N = size(Xp,2);
    C = CMat(1:N,:);
end

fprintf('Got outside the if/else loop \n')
CKSym = BuildAdjacency(thrC(C,rho));
grps = SpectralClustering(CKSym,n); 
grps = bestMap(s,grps);

s = reshape(s, size(grps));
confmat = confusionmat(s,grps);
%confmat = confmat(2:end, 2:end);
accs = diag(confmat) ./ sum(confmat, 2);
overall_acc = mean(accs);