import os
import pickle
#import pandas as pd
import numpy as np
from collections import defaultdict
#from functools import partial
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
#from sklearn.feature_selection import SequentialFeatureSelector
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from sklearn.linear_model import LogisticRegression
from lifelines import KaplanMeierFitter

from .utils import *
from .Dataset import *
from .Integrator import *
from .PredictionModel import *


class IntegrationRiskAnalysis:
    def __init__(self, args, config_data_args, integration_args, prediction_args):
        self.__dict__.update(args)
        self.integration_args = integration_args
        self.prediction_args = prediction_args
        self.res_collect = defaultdict(dict)
        #self.res_collect = defaultdict(partial(defaultdict, dict))

        # Cohort data
        cohort = Cohort(in_path=os.path.join(self.cohort_path, self.cohort_file), covariate_columns=self.cohort_cov, withdrawals_path=self.withdrawals, optimal_baseline=self.optimal_baseline, baseline_field=self.baseline_field, end_study=self.end_study_date, downstream_keep_size=(1-self.cohort_integration_size), seed=self.seed)

        # Prediction factors
        self.predictors_dict = {}  # dict of predictor objects (to be populated)
        join_predictors_df = None  # dataframe of all joint predictors (to be defined), useful to subset participants (not for anaylses)
        part_in_a_predictor = set()  # set of participants with data from at least one predictor (to be populated)
        first_done = False  # iteration marker
        pred_categories = ""  # considered prediction categories (to be defined)
        #modalities = {}  # dict modality_name: n_factors for the modalities to consider in the integration and risk analyses
        for pred_category, p in config_data_args.items():  # iterate over prediction factors categories
            pred_categories = pred_categories + pred_category + "_"
            for pred_name, pred in p.items():  # iterate over prediction factors and load
                pred_path = pred["path"]  # path for the current predictor
                pred_cov = pred["cov"]  # covariates to consider for the current predictor (None for considering all)
                pred_n_factors = pred["n_factors"]  # number of factors the current predictor contributes to (<=0 if not in the integration)
                pred_type = pred["type"]  # predictor type (continuous, binary, count)
                self.predictors_dict[pred_name] = Predictor(in_path=pred_path, covariate_columns=pred_cov, withdrawals_path=self.withdrawals, remove_vif_features_threshold=self.remove_vif_features_threshold, n_factors=pred_n_factors, type=pred_type, downstream_uids=cohort.get_uids())
                #curr_df = self.predictors_dict[pred_name].get_df().copy()  # current predictor dataframe
                curr_df = self.predictors_dict[pred_name].get_df_downstream().copy()  # current predictor downstream dataframe
                if pred_n_factors > 0:
                    part_in_a_predictor.update(curr_df.index)  # add current participants
                if first_done:
                    join_predictors_df = join_predictors_df.join(curr_df, how="inner")  # join subsequent datasets
                else:
                    join_predictors_df = curr_df  # first dataset
                    first_done = True  # update iteration marker

        self.out_path = os.path.join(self.out_path, pred_categories, os.path.dirname(self.cohort_file), self.analysis_tag)
        os.makedirs(self.out_path, exist_ok=True)
        self.out_path_individual_res = os.path.join(self.out_path, "individual_results")
        os.makedirs(self.out_path_individual_res, exist_ok=True)

        # Integrator
        integrated_df = None  # dataframe of integrated predictors to consider for analyses (to be defined)
        integrator = self.get_integrator()
        integrated_df = integrator.fit_transform()  # integrated downstream dataset; None if zero modalities to integrate (use only cohort covariates)
        print('\n')
        print('Datasets integrated successfully')

        # Full integrated dataset
        self.df = cohort.get_df().copy()
        if not self.latent_impute:  # if not solving missingness in the latent space, then the prediction dataset is subsetted to the cohort individuals with all data available (considered on the integrated modalities and covariates)
            self.df = self.df.join(join_predictors_df, how='inner')
        cov = []
        if integrated_df is not None:  # at least one modality to integrate
            self.df = self.df.join(integrated_df, how='inner', lsuffix='_')
            cov = list(integrated_df.columns)
        self.df = self.df[cohort.get_cov() + cov]  # subsetting to the modalities and covariates useful for prediction
        # TODO Line below necessary?
        self.df = self.df.loc[[x for x in self.df.index if x in part_in_a_predictor], :]  # subsetting to the participants having at least one modality available
        self.df = self.df.dropna()  # only subjects with non-missing information on the selected covariates (no imputation)

        # k fold for cross-validation
        self.kfold = StratifiedKFold(n_splits=self.n_folds, random_state=self.seed, shuffle=True)


    # This function returns the Integrator object based on the selected model configuration
    def get_integrator(self):
        method = get_config_model(self.integration_args)
        params = self.integration_args[method]["params"]
        if method == "mofa":
            return Mofa(mod_dict=self.predictors_dict, seed=self.seed, out_path=self.out_path, dpi=self.dpi, data_df=params["data_df"], dropR2=params["dropR2"], dropR2_posteriori=params["dropR2_posteriori"])
        elif method == "concat":
            return Concatenator(mod_dict=self.predictors_dict, seed=self.seed, out_path=self.out_path, dpi=self.dpi, pca=params["pca"])
        elif method == "ajive":
            return Ajive(mod_dict=self.predictors_dict, seed=self.seed, out_path=self.out_path, dpi=self.dpi, n_elbows=params["n_elbows"])
        else:
            raise Exception(method, "is not a valid integration method.")
        

    # This function returns the PredictionModel object based on the selected model configuration
    def get_prediction_model(self):
        method = get_config_model(self.prediction_args)
        params = self.prediction_args[method]["params"]
        if method == "cox":
            return Cox(name=method, penalizer=params["penalizer"], l1_ratio=params["l1_ratio"])
        elif method == "rsf":
            return RandomSurvForest(name=method, n_estimators=params["n_estimators"], min_samples_split=params["min_samples_split"], min_samples_leaf=params["min_samples_leaf"], max_samples=params["max_samples"], max_features=params["max_features"], seed=self.seed)
        elif method == "deepsurv":
            return DeepSurv(name=method, structure=params["structure"], lr=params["lr"], num_epochs=params["num_epochs"], dropout=params["dropout"], batch_normalization=params["batch_normalization"])
        elif method == "deephit":
            return DeepHit(name=method, structure=params["structure"], lr=params["lr"], num_epochs=params["num_epochs"], dropout=params["dropout"], batch_normalization=params["batch_normalization"], num_durations=params["num_durations"], seed=self.seed)
        elif method == "xgboostsurv":
            return XGBoostSurv(name=method, n_estimators=params["n_estimators"], max_depth=params["max_depth"], subsample=params["subsample"], learning_rate=params["learning_rate"], reg_lambda=params["reg_lambda"], reg_alpha=params["reg_alpha"], seed=self.seed)
        elif method == "logregrs":
            return LogRegrs(name=method, penalty=params["penalty"], C=params["C"], l1_ratio=params["l1_ratio"], class_weight=params["class_weight"], seed=self.seed)
        elif method == "logregrssm":
            return LogRegrsSM(name=method, alpha=params["alpha"])
        elif method == "nb":
            return NaiveBayes(name=method)
        elif method == "adaboost":
            return AdaBoost(name=method, n_estimators=params["n_estimators"], learning_rate=params["learning_rate"], seed=self.seed)
        elif method == "xgboostclf":
            return XGBoostClf(name=method, n_estimators=params["n_estimators"], max_depth=params["max_depth"], subsample=params["subsample"], learning_rate=params["learning_rate"], reg_lambda=params["reg_lambda"], reg_alpha=params["reg_alpha"], seed=self.seed)
        elif method == "dbscan":
            return Dbscan(name=method, seed=self.seed, eps=params["eps"], min_samples=params["min_samples"])
        elif method == "kmeans":
            return Kmeans(name=method, seed=self.seed, n_clusters=params["n_clusters"])
        else:
            raise Exception(method, "is not a valid prediction method.")
        

    # This function returns True if the type of the PredictionModel object is survival, False if it is classification or clustering; it raises an exception in case of invalid PredictionModel type
    def is_survival(self):
        pred_type = self.get_prediction_model().get_type()  # prediction model type
        if pred_type == "survival":
            return True
        elif (pred_type == "classification") or (pred_type == "clustering"):
            return False
        else:
            raise Exception(pred_type, "is not a valid prediction model type.")


    # This function returns True if the type of the PredictionModel object is classification, False if it is survival or clustering; it raises an exception in case of invalid PredictionModel type
    def is_classification(self):
        pred_type = self.get_prediction_model().get_type()  # prediction model type
        if pred_type == "classification":
            return True
        elif (pred_type == "survival") or (pred_type == "clustering"):
            return False
        else:
            raise Exception(pred_type, "is not a valid prediction model type.")
        

    # This function returns True if the type of the PredictionModel object is clustering, False if it is classification or survival; it raises an exception in case of invalid PredictionModel type
    def is_clustering(self):
        pred_type = self.get_prediction_model().get_type()  # prediction model type
        if pred_type == "clustering":
            return True
        elif (pred_type == "classification") or (pred_type == "survival"):
            return False
        else:
            raise Exception(pred_type, "is not a valid prediction model type.")


    # This function returns train and test data given train and test indexes
    def get_train_test(self, train_i, test_i):
        data_train = self.df.iloc[train_i, :].copy()
        data_test = self.df.iloc[test_i, :].copy()
        print('Train shape:', data_train.shape, '-', data_train['E_target'].value_counts()[1], 'positive endpoint')
        print('Test shape:', data_test.shape, '-', data_test['E_target'].value_counts()[1], 'positive endpoint')
        return data_train, data_test
    

    # This function adds add_df dataframe to train_df dataframe (thus increasing training size), and returns the new concatenated shuffled train set
    def add_to_train(self, train_df, add_df):
        return pd.concat([train_df, add_df], verify_integrity=True).sample(frac=1., random_state=self.seed)

    
    # This function returns the dataframe for prediction, considering whether it is a survival analysis, classification or clustering task
    def get_prediction_df(self):
        df_ = self.df.copy()
        if self.is_survival():  # nothing to do: all the participants can be fitted to a survival model
            print('\n\n\n---------- SURVIVAL ANALYSIS')
        else:  # classification or clustering
            print('\n\n\n----------', 'CLUSTERING' if self.is_clustering() else 'CLASSIFICATION')
            N = self.years_risk_classification * 12  # number of months corresponding to the threshold of self.years_risk_classification

            # Remove the participants who exited the study without event before self.years_risk_classification years
            excluding_subj = df_[(df_['E_target'] == 0) & (df_['T_target'] < N)].index
            df_ = df_.drop(index=excluding_subj)
            print(len(excluding_subj), 'subjects removed: exited study before', self.years_risk_classification, 'years without event')

            # Set target=0 to participants having the event after the threshold of self.years_risk_classification
            changing_subj = df_[(df_['E_target'] == 1) & (df_['T_target'] > N)].index
            df_.loc[changing_subj, 'E_target'] = 0
            print(len(changing_subj), 'subjects now have new target=0: event experienced after', self.years_risk_classification, 'years')

        return df_


    # This function fits a model and predicts in cross-validation and for the full dataset
    def fit_predict(self):
        self.fit()
        self.predict()


    # This function fits a model in cross-validation and for the full dataset
    def fit(self):
        self.model = [None for i in range(self.kfold.get_n_splits())]
        self.df_train = [None for i in range(self.kfold.get_n_splits())]
        self.df_test = [None for i in range(self.kfold.get_n_splits())]
        self.model_kinship = [None for i in range(self.kfold.get_n_splits())]
        self.df_train_kinship = [None for i in range(self.kfold.get_n_splits())]
        self.df_test_kinship = [None for i in range(self.kfold.get_n_splits())]
        print('\n\n\n\n\n--------------- DOWNSTREAM MODEL FITTING')
        print('Features:', self.df.columns)

        # Adapt dataset to prediction type (classification, survival or clustering)
        self.df = self.get_prediction_df()

        # Full dataset (clustering only, no test prediction)
        if self.is_clustering():
            print('\n\n\n---------- Full dataset')
            print('Shape:', self.df.shape, '-', self.df['E_target'].value_counts()[1], 'positive endpoint')
            if self.scaling:
                self.df_train_full, _ = std_scale(df=self.df.copy())
            else:
                self.df_train_full = self.df.copy()
            self.df_test_full = None
            self.model_full = self.get_prediction_model()
            self.model_full.fit(data=self.df_train_full)  # fit model on the full dataset       
        else:
            # Train-test split
            if self.genetic_kinship_exclude:
                gen_kinship = pd.read_csv(self.genetic_kinship, index_col="uid")  # load genetic kinship information
                kinship = gen_kinship[gen_kinship["Genetic_kinship_to_other_participants"] != 0].index  # participants with kinship
                gen_kinship_exclude = set(self.df.index).intersection(set(kinship))  # participants to exclude from cross-validation and test due to kinship
                gen_kinship_exclude_df = self.df.copy().loc[gen_kinship_exclude, :]  # dataframe of participants to exclude from cross-validation and test due to kinship
                print(len(gen_kinship_exclude), 'subjects to exclude from cross-validation and test due to genetic kinship!')
                # Splitting after removing participants to exclude, keeping the original train-test split ratio (gen_kinship_exclude will be added again to the full training)
                df_kinship_excluded = self.df.drop(index=gen_kinship_exclude)
                self.df, self.df_heldout_test = train_test_split(df_kinship_excluded, test_size=int(self.test_size*len(self.df)), random_state=self.seed, shuffle=True, stratify=df_kinship_excluded['E_target'])
            else:  # usual train-test split
                self.df, self.df_heldout_test = train_test_split(self.df, test_size=self.test_size, random_state=self.seed, shuffle=True, stratify=self.df['E_target'])

            # Feature selection
            self.features_use = list(self.df.columns)
            self.features_use.remove('E_target')
            self.features_use.remove('T_target')
            if self.feature_selection_classification and self.is_classification():
                print('\n\n\n----- Sequential Forward Feature Selection')
                log_regrs = LogisticRegression()  # sequential forward feature selection based on logistic regression
                #sfs = SequentialFeatureSelector(log_regrs, n_features_to_select=4, scoring="roc_auc", cv=5) #tol=0.005  # AUC improvement needed to select the next feature
                sfs = SFS(log_regrs, k_features="parsimonious", forward=True, floating=False, scoring="roc_auc", cv=self.n_folds, verbose=2, n_jobs=-1)  # AUC improvement needed to select the next feature
                sfs.fit(X=self.df.drop(columns=['E_target', 'T_target']), y=self.df['E_target'])
                #self.features_use = sfs.get_feature_names_out(input_features=self.features_use)  # selected features
                self.features_use = sfs.k_feature_names_  # selected features
                #print(sfs.get_support())
                #print(sfs.k_feature_idx_)
                print('\n')
                print(len(self.features_use), 'features selected by Sequential Forward Feature Selection')
                print(self.features_use)
            # Train and test sets considered on the selected features
            self.df = self.df[list(self.features_use) + ['E_target', 'T_target']]
            self.df_heldout_test = self.df_heldout_test[list(self.features_use) + ['E_target', 'T_target']]

            # Cross-validation
            for i, (train_index, test_index) in enumerate(self.kfold.split(np.zeros(len(self.df)), self.df['E_target'])):
                print('\n\n\n---------- Fold', i)
                df_train, df_test = self.get_train_test(train_i=train_index, test_i=test_index)  # train and test data
                if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                    df_train_kinship = self.add_to_train(train_df=df_train, add_df=gen_kinship_exclude_df)
                    df_test_kinship = df_test.copy()
                if self.scaling:
                    df_train, df_test = std_scale(df=df_train, df_test=df_test)  # scale data
                    if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                        df_train_kinship, df_test_kinship = std_scale(df=df_train_kinship, df_test=df_test_kinship)  # scale data
                
                # Fit model
                self.model[i] = self.get_prediction_model()
                self.model[i].fit(data=df_train)  # fit model on train data

                self.df_train[i] = df_train.copy()
                self.df_test[i] = df_test.copy()

                if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                    print('\n----- with genetic kinship participants only in the train set')
                    print('Train shape:', df_train_kinship.shape, '-', df_train_kinship['E_target'].value_counts()[1], 'positive endpoint')
                    print('Test shape:', df_test_kinship.shape, '-', df_test_kinship['E_target'].value_counts()[1], 'positive endpoint')
                    self.model_kinship[i] = self.get_prediction_model()
                    self.model_kinship[i].fit(data=df_train_kinship)  # fit model on train data
                    self.df_train_kinship[i] = df_train_kinship.copy()
                    self.df_test_kinship[i] = df_test_kinship.copy()

            # Held-out test
            print('\n\n\n---------- Held-out test')
            print('Train shape:', self.df.shape, '-', self.df['E_target'].value_counts()[1], 'positive endpoint')
            print('Test shape:', self.df_heldout_test.shape, '-', self.df_heldout_test['E_target'].value_counts()[1], 'positive endpoint')
            if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                df_train_kinship = self.add_to_train(train_df=self.df, add_df=gen_kinship_exclude_df)
                df_test_kinship = self.df_heldout_test.copy()
                print('\n----- Held-out test with genetic kinship participants only in the train set')
                print('Train shape:', df_train_kinship.shape, '-', df_train_kinship['E_target'].value_counts()[1], 'positive endpoint')
                print('Test shape:', df_test_kinship.shape, '-', df_test_kinship['E_target'].value_counts()[1], 'positive endpoint')
            #df_train = std_scale(df=self.df)[0] if self.scaling else self.df
            if self.scaling:
                df_train, df_test = std_scale(df=self.df, df_test=self.df_heldout_test)
                if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                    df_train_kinship, df_test_kinship = std_scale(df=df_train_kinship, df_test=df_test_kinship)
            else:
                df_train = self.df.copy()
                df_test = self.df_heldout_test.copy()
            self.model_full = self.get_prediction_model()
            self.model_full.fit(data=df_train)  # fit model on the full dataset
            self.df_train_full = df_train.copy()
            #self.df_test_full = None
            self.df_test_full = df_test.copy()
            if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                self.model_full_kinship = self.get_prediction_model()
                self.model_full_kinship.fit(data=df_train_kinship)  # fit model on the full dataset
                self.df_train_full_kinship = df_train_kinship.copy()
                self.df_test_full_kinship = df_test_kinship.copy()


    # This function predicts in cross-validation and for the full dataset
    def predict(self):
        if self.is_clustering():
            num_clusters = self.model_full.num_clusters()
            score = self.model_full.score(data=self.df_train_full)
            y_true, y_predict, silhouette = score["y_true"], score["y_predict"], score["score"]
            self.res_collect["Full_dataset"]["df"] = self.df_train_full
            self.res_collect["Full_dataset"]["Num_clusters"] = num_clusters
            self.res_collect["Full_dataset"]["Silhouette_score"] = silhouette
            self.res_collect["Full_dataset"]["y_true"] = y_true
            self.res_collect["Full_dataset"]["y_predict"] = y_predict

            print('\n\n\n\n\n----- SUMMARY')
            print(self.model_full.get_name(), 'model - Full dataset')
            print("Number of identified clusters:", num_clusters)
            print("Silhouette score:", silhouette)
            pd.DataFrame(data=[num_clusters, silhouette], index=['Number of identified clusters', 'Silhouette score']).to_csv(os.path.join(self.out_path, 'results.csv'), header=False)
            score_export = score.copy()
            score_export.pop("score")
            pd.DataFrame(data=score_export, index=self.df_train_full.index).to_csv(os.path.join(self.out_path_individual_res, 'predictions.csv'))
        else:
            # Cross-validation
            kfold_auc_c_index = []
            kfold_auc_c_index_kinship = []
            kfold_ap = []
            kfold_ap_kinship = []
            kfold_brier = []
            kfold_brier_kinship = []
            for i in range(self.kfold.get_n_splits()):  # iterate over folds
                model = self.model[i]
                df_train = self.df_train[i]
                df_test = self.df_test[i]
                score = model.score(data=df_test)
                y_true, y_predict, auc_c_index = score["y_true"], score["y_predict"], score["score"]
                self.res_collect[f"Fold{i}"]["df_train"] = df_train
                self.res_collect[f"Fold{i}"]["df_test"] = df_test
                self.res_collect[f"Fold{i}"]["Concordance_index" if self.is_survival() else "AUC"] = auc_c_index
                self.res_collect[f"Fold{i}"]["y_true"] = y_true
                self.res_collect[f"Fold{i}"]["y_predict"] = y_predict
                score_export = score.copy()
                score_export.pop("score")
                if self.is_classification():  # additional metrics
                    ap, brier = score["average_precision_score"], score["brier_score_loss"]
                    self.res_collect[f"Fold{i}"]["Average_precision"] = ap
                    self.res_collect[f"Fold{i}"]["Brier_score"] = brier
                    kfold_ap.append(ap)
                    kfold_brier.append(brier)
                    score_export.pop("average_precision_score")
                    score_export.pop("brier_score_loss")
                pd.DataFrame(data=score_export, index=df_test.index).to_csv(os.path.join(self.out_path_individual_res, f'predictions_fold{i}.csv'))
                kfold_auc_c_index.append(auc_c_index)
                if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                    model = self.model_kinship[i]
                    df_train = self.df_train_kinship[i]
                    df_test = self.df_test_kinship[i]
                    score = model.score(data=df_test)
                    y_true, y_predict, auc_c_index = score["y_true"], score["y_predict"], score["score"]
                    self.res_collect[f"Fold{i}"]["df_train_genKinshipAccounted"] = df_train
                    self.res_collect[f"Fold{i}"]["df_test_genKinshipAccounted"] = df_test
                    self.res_collect[f"Fold{i}"]["Concordance_index_genKinshipAccounted" if self.is_survival() else "AUC_genKinshipAccounted"] = auc_c_index
                    self.res_collect[f"Fold{i}"]["y_true_genKinshipAccounted"] = y_true
                    self.res_collect[f"Fold{i}"]["y_predict_genKinshipAccounted"] = y_predict
                    score_export = score.copy()
                    score_export.pop("score")
                    if self.is_classification():  # additional metrics
                        ap, brier = score["average_precision_score"], score["brier_score_loss"]
                        self.res_collect[f"Fold{i}"]["Average_precision_genKinshipAccounted"] = ap
                        self.res_collect[f"Fold{i}"]["Brier_score_genKinshipAccounted"] = brier
                        kfold_ap_kinship.append(ap)
                        kfold_brier_kinship.append(brier)
                        score_export.pop("average_precision_score")
                        score_export.pop("brier_score_loss")
                    pd.DataFrame(data=score_export, index=df_test.index).to_csv(os.path.join(self.out_path_individual_res, f'predictions_genKinshipTrainOnly_fold{i}.csv'))
                    kfold_auc_c_index_kinship.append(auc_c_index)
            
            # Held-out test
            #c_index = self.model_full.score(data=self.df_train_full)
            score = self.model_full.score(data=self.df_test_full)
            y_true, y_predict, auc_c_index = score["y_true"], score["y_predict"], score["score"]
            self.res_collect["Full_dataset_heldout_test"]["df_train"] = self.df_train_full
            self.res_collect["Full_dataset_heldout_test"]["df_test"] = self.df_test_full
            self.res_collect["Full_dataset_heldout_test"]["Concordance_index" if self.is_survival() else "AUC"] = auc_c_index
            self.res_collect["Full_dataset_heldout_test"]["y_true"] = y_true
            self.res_collect["Full_dataset_heldout_test"]["y_predict"] = y_predict
            if self.is_classification():  # additional metrics
                ap, brier = score["average_precision_score"], score["brier_score_loss"]
                self.res_collect["Full_dataset_heldout_test"]["Average_precision"] = ap
                self.res_collect["Full_dataset_heldout_test"]["Brier_score"] = brier
            if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                score_kinship = self.model_full_kinship.score(data=self.df_test_full_kinship)
                y_true_kinship, y_predict_kinship, auc_c_index_kinship = score_kinship["y_true"], score_kinship["y_predict"], score_kinship["score"]
                self.res_collect["Full_dataset_heldout_test"]["df_train_genKinshipAccounted"] = self.df_train_full_kinship
                self.res_collect["Full_dataset_heldout_test"]["df_test_genKinshipAccounted"] = self.df_test_full_kinship
                self.res_collect["Full_dataset_heldout_test"]["Concordance_index_genKinshipAccounted" if self.is_survival() else "AUC_genKinshipAccounted"] = auc_c_index_kinship
                self.res_collect["Full_dataset_heldout_test"]["y_true_genKinshipAccounted"] = y_true_kinship
                self.res_collect["Full_dataset_heldout_test"]["y_predict_genKinshipAccounted"] = y_predict_kinship
                if self.is_classification():  # additional metrics
                    ap_kinship, brier_kinship = score_kinship["average_precision_score"], score_kinship["brier_score_loss"]
                    self.res_collect["Full_dataset_heldout_test"]["Average_precision_genKinshipAccounted"] = ap_kinship
                    self.res_collect["Full_dataset_heldout_test"]["Brier_score_genKinshipAccounted"] = brier_kinship

            print('\n\n\n\n\n----- SUMMARY')
            print(self.model_full.get_name(), 'model - Cross-validation', "Concordance_index" if self.is_survival() else "AUC", ':', kfold_auc_c_index, '(mean', np.mean(kfold_auc_c_index), ', std', np.std(kfold_auc_c_index), ')')
            print(self.model_full.get_name(), 'model - Held-out test', "Concordance_index" if self.is_survival() else "AUC", '(full dataset):', auc_c_index)
            score_train_ = self.model_full.score(data=self.df_train_full)
            y_true_train, y_predict_train, score_train = score_train_["y_true"], score_train_["y_predict"], score_train_["score"]
            print(self.model_full.get_name(), 'model - Train', "Concordance_index" if self.is_survival() else "AUC", '(full dataset):', score_train)
            pd.DataFrame({"Concordance_index" if self.is_survival() else "AUC": kfold_auc_c_index + [np.mean(kfold_auc_c_index), np.std(kfold_auc_c_index), auc_c_index, score_train]}, index=["CV fold" + str(i) for i in range(self.kfold.get_n_splits())] + ["CV mean", "CV std", "Held-out test", "Train"]).to_csv(os.path.join(self.out_path, 'results.csv'))
            score_export = score.copy()
            score_export.pop("score")
            if self.is_classification():  # additional metrics
                pd.DataFrame({"Average_precision": kfold_ap + [np.mean(kfold_ap), np.std(kfold_ap), ap, score_train_["average_precision_score"]]}, index=["CV fold" + str(i) for i in range(self.kfold.get_n_splits())] + ["CV mean", "CV std", "Held-out test", "Train"]).to_csv(os.path.join(self.out_path, 'results_ap.csv'))
                pd.DataFrame({"Brier_score": kfold_brier + [np.mean(kfold_brier), np.std(kfold_brier), brier, score_train_["brier_score_loss"]]}, index=["CV fold" + str(i) for i in range(self.kfold.get_n_splits())] + ["CV mean", "CV std", "Held-out test", "Train"]).to_csv(os.path.join(self.out_path, 'results_brier.csv'))
                score_export.pop("average_precision_score")
                score_export.pop("brier_score_loss")
            pd.DataFrame(data=score_export, index=self.df_test_full.index).to_csv(os.path.join(self.out_path_individual_res, 'predictions_heldouttest.csv'))
            if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                print('\n----- SUMMARY with genetic kinship participants only in the train set')
                print(self.model_full_kinship.get_name(), 'model - Cross-validation', "Concordance_index" if self.is_survival() else "AUC", ':', kfold_auc_c_index_kinship, '(mean', np.mean(kfold_auc_c_index_kinship), ', std', np.std(kfold_auc_c_index_kinship), ')')
                print(self.model_full_kinship.get_name(), 'model - Held-out test', "Concordance_index" if self.is_survival() else "AUC", '(full dataset):', auc_c_index_kinship)
                score_train_kinship_ = self.model_full_kinship.score(data=self.df_train_full_kinship)
                y_true_train_kinship, y_predict_train_kinship, score_train_kinship = score_train_kinship_["y_true"], score_train_kinship_["y_predict"], score_train_kinship_["score"]
                print(self.model_full_kinship.get_name(), 'model - Train', "Concordance_index" if self.is_survival() else "AUC", '(full dataset):', score_train_kinship)
                pd.DataFrame({"Concordance_index" if self.is_survival() else "AUC": kfold_auc_c_index_kinship + [np.mean(kfold_auc_c_index_kinship), np.std(kfold_auc_c_index_kinship), auc_c_index_kinship, score_train_kinship]}, index=["CV fold" + str(i) for i in range(self.kfold.get_n_splits())] + ["CV mean", "CV std", "Held-out test", "Train"]).to_csv(os.path.join(self.out_path, 'results_genKinshipTrainOnly.csv'))
                score_kinship_export = score_kinship.copy()
                score_kinship_export.pop("score")
                if self.is_classification():  # additional metrics
                    pd.DataFrame({"Average_precision": kfold_ap_kinship + [np.mean(kfold_ap_kinship), np.std(kfold_ap_kinship), ap_kinship, score_train_kinship_["average_precision_score"]]}, index=["CV fold" + str(i) for i in range(self.kfold.get_n_splits())] + ["CV mean", "CV std", "Held-out test", "Train"]).to_csv(os.path.join(self.out_path, 'results_ap_genKinshipTrainOnly.csv'))
                    pd.DataFrame({"Brier_score": kfold_brier_kinship + [np.mean(kfold_brier_kinship), np.std(kfold_brier_kinship), brier_kinship, score_train_kinship_["brier_score_loss"]]}, index=["CV fold" + str(i) for i in range(self.kfold.get_n_splits())] + ["CV mean", "CV std", "Held-out test", "Train"]).to_csv(os.path.join(self.out_path, 'results_brier_genKinshipTrainOnly.csv'))
                    score_kinship_export.pop("average_precision_score")
                    score_kinship_export.pop("brier_score_loss")
                pd.DataFrame(data=score_kinship_export, index=self.df_test_full_kinship.index).to_csv(os.path.join(self.out_path_individual_res, 'predictions_genKinshipTrainOnly_heldouttest.csv'))
            #print('Cox model - Train concordance index (full dataset):', c_index)


    # This function estimates and saves the Kaplan-Meier survival curve
    def save_kaplan_meier(self):
        sex_cov = 'CAT_Sex'
        sex_stratified = sex_cov in self.cohort_cov  # if considering sex in the covariates, then stratify the curve estimation by sex
        T = self.df['T_target']#.map(lambda x: x.months)
        E = self.df['E_target']

        # Kaplan-Meier curve
        kmf = KaplanMeierFitter()
        ax = plt.subplot(111)
        if sex_stratified:
            male = (self.df[sex_cov] == 1)  # mask for male subjects
            kmf.fit(durations=T[male], event_observed=E[male], label='Male')
            kmf.plot_survival_function(ax=ax)#, at_risk_counts=True)
            kmf.fit(durations=T[~male], event_observed=E[~male], label='Female')
            kmf.plot_survival_function(ax=ax)#, at_risk_counts=True)
        else:
            kmf.fit(durations=T, event_observed=E)
            kmf.plot_survival_function(ax=ax)  #at_risk_counts=True
        #plt.legend()
        plt.title('Kaplan-Meier curve (months) - Full dataset excluding held-out test')
        plt.savefig(os.path.join(self.out_path, 'kaplan-meier.png'), dpi=self.dpi)
        plt.close()


    # This function saves to the output folder the log file path (if provided)
    def save_log(self):
        if self.log_path:  # save log_path to self.out_path only if log_path has been provided
            log_out_file = os.path.join(self.out_path, "log_path.txt")
            f = open(log_out_file, "x")
            f.write(self.log_path)
            f.close()
            print('\n\n\n--- log path successfully saved to:', log_out_file)


    # This function saves results
    def save_results(self):
        # Save results
        with open(os.path.join(self.out_path, "results.pkl"), "wb") as f:
            pickle.dump(self.res_collect, f)

        # Save models
        out_path = os.path.join(self.out_path, "Models")
        os.makedirs(out_path, exist_ok=True)
        if not(self.is_clustering()):
            for n_fold in range(self.kfold.get_n_splits()):
                self.model[n_fold].save_interpretation(data=self.df_train[n_fold], out_path=os.path.join(out_path, f"{self.model[n_fold].get_name()}_fold{n_fold}"), dpi=self.dpi)
                with open(os.path.join(out_path, f"{self.model[n_fold].get_name()}_fold{n_fold}.pkl"), "wb") as f:
                    pickle.dump(self.model[n_fold].get_model(), f)
                if self.genetic_kinship_exclude:  # version with kinship participants in the train set
                    self.model_kinship[n_fold].save_interpretation(data=self.df_train_kinship[n_fold], out_path=os.path.join(out_path, f"{self.model_kinship[n_fold].get_name()}_fold{n_fold}_genKinshipAccounted"), dpi=self.dpi)
                    with open(os.path.join(out_path, f"{self.model_kinship[n_fold].get_name()}_fold{n_fold}_genKinshipAccounted.pkl"), "wb") as f:
                        pickle.dump(self.model_kinship[n_fold].get_model(), f)
        self.model_full.save_interpretation(data=self.df_train_full, out_path=os.path.join(out_path, f"{self.model_full.get_name()}_fullDataset"), dpi=self.dpi)
        with open(os.path.join(out_path, f"{self.model_full.get_name()}_fullDataset.pkl"), "wb") as f:
            pickle.dump(self.model_full.get_model(), f)
        if self.genetic_kinship_exclude and not(self.is_clustering()):  # version with kinship participants in the train set
            self.model_full_kinship.save_interpretation(data=self.df_train_full_kinship, out_path=os.path.join(out_path, f"{self.model_full_kinship.get_name()}_fullDataset_genKinshipAccounted"), dpi=self.dpi)
            with open(os.path.join(out_path, f"{self.model_full_kinship.get_name()}_fullDataset_genKinshipAccounted.pkl"), "wb") as f:
                pickle.dump(self.model_full_kinship.get_model(), f)

        # Save model calibration curves (for the model trained on the full dataset)
        self.model_full.save_calibration(data=self.df_train_full, 
                                         out_path=os.path.join(self.out_path, 'Survival_calibration_curves_fullTrain'), 
                                         dpi=self.dpi)  # train set
        self.model_full.save_calibration(data=self.df_test_full, 
                                         out_path=os.path.join(self.out_path, 'Survival_calibration_curves_heldoutTest'), 
                                         dpi=self.dpi)  # held-out test set
        if self.genetic_kinship_exclude and not(self.is_clustering()):  # version with kinship participants in the train set
            self.model_full_kinship.save_calibration(data=self.df_train_full_kinship, 
                                                     out_path=os.path.join(self.out_path, 'Survival_calibration_curves_fullTrain_genKinshipAccounted'), 
                                                     dpi=self.dpi)  # train set
            self.model_full_kinship.save_calibration(data=self.df_test_full_kinship, 
                                                     out_path=os.path.join(self.out_path, 'Survival_calibration_curves_heldoutTest_genKinshipAccounted'), 
                                                     dpi=self.dpi)  # held-out test set
        
        # Save Kaplan-Meier curve estimation (only if survival analysis)
        if self.is_survival():
            self.save_kaplan_meier()

        # Save log file path
        self.save_log()

        # Print out_path for reference
        print('\n\n\n')
        print('out_path:', self.out_path)
