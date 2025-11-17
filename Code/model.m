function [predLabels, MdlAccuracy] = model(DataVector, gtforeground, gtVector, learner, cv)

Mdl = fitcecoc(DataVector(cv.training,:),gtVector(cv.training,:), "Learners", learner);
[MdlLabelOut,~] = predict(Mdl,DataVector(cv.test,:));

[trainpreds, ~] = predict(Mdl, DataVector(cv.training,:));

MdlAccuracy = sum(MdlLabelOut == gtVector(cv.test))/numel(cv.test);
fprintf("Overall Classification Accuracy with %s = %s %% \n", learner, num2str(MdlAccuracy.*100))

%predLabels = gtforeground;
predLabels = false(145,145);
predLabels(cv.training) = trainpreds;
predLabels(cv.test) = MdlLabelOut;

end