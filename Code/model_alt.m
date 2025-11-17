function [predLabels, MdlAccuracy] = model_alt(DataVector_train, DataVector_test, gtVector_train, gtVector_test, locTrain, gtpartition, learner)

Mdl = fitcecoc(DataVector_train(locTrain,:),gtVector_train(locTrain,:), "Learners", learner);
[MdlLabelOut,~] = predict(Mdl,DataVector_test);

MdlAccuracy = sum(MdlLabelOut == gtVector_test)/numel(gtVector_test);
fprintf("Overall Classification Accuracy with %s = %s %% \n", learner, num2str(MdlAccuracy.*100))

predLabels = gtpartition;
predLabels(:) = MdlLabelOut;

end