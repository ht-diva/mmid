import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, silhouette_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier
import statsmodels.api as sm
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index as c_index_lifelines
from lifelines.calibration import survival_probability_calibration
from sksurv.ensemble import RandomSurvivalForest
from sklearn.inspection import permutation_importance
from pysurvival.models.semi_parametric import NonLinearCoxPHModel
#from pysurvival.utils.metrics import concordance_index as c_index_pysurvival
import torch
import torchtuples as tt
from pycox.models import DeepHitSingle
import xgboost
from xgboost import XGBClassifier


### Prediction object
class PredictionModel:
    def __init__(self, name):
        self.name = name
        self.type = None
        self.model = None


    # This function returns the prediction model's name
    def get_name(self):
        return self.name
    

    # This function returns the prediction model's type (classification, survival or clustering)
    def get_type(self):
        return self.type
    

    # This function returns the library model
    def get_model(self):
        return self.model


    # This function returns X (data without target) from data with target
    def get_X_from_data(self, data):
        return data.drop(columns=['E_target', 'T_target'])


    # This function returns y (target) from data with target
    def get_y_from_data(self, data):
        pass


    # This function returns the binary target from data with target
    def get_etarget_from_data(self, data):
        return data['E_target']


    # This function returns the time-to-target from data with target
    def get_ttarget_from_data(self, data):
        return data['T_target']


    # This functions returns the binary target and the time-to-target from data with target
    def get_etarget_ttarget_from_data(self, data):
        return {
            "E_target": self.get_etarget_from_data(data).values, 
            "T_target": self.get_ttarget_from_data(data).values
        }


    # This function fits the model on X (data with target)
    def fit(self, data):
        self.model.fit(self.get_X_from_data(data), self.get_y_from_data(data))


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        pass


    # This function predicts on X (data with target), returning the prediction and a default prediction score (and possibly other scores)
    def score(self, data):
        pass
    

    # This function saves interpretations (plots, tables, ...) related to the model
    def save_interpretation(self, data, out_path, dpi):
        pass


    # This function plots and saves the model calibration curves
    def save_calibration(self, data, out_path, dpi):
        pass




## Classification object (methods work for models from scikit-learn library)
class ClassificationModel(PredictionModel):
    def __init__(self, name):
        super().__init__(name)
        self.type = "classification"


    # This function returns y (target) from data with target
    def get_y_from_data(self, data):
        #return data['E_target']
        return self.get_etarget_from_data(data)


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        return self.model.predict_proba(self.get_X_from_data(data))[:, 1]


    # This function predicts on X (data with target), returning the prediction and the ROC AUC score, the average precision score, and the Brier score loss
    def score(self, data):
        y_true = self.get_y_from_data(data)
        y_predict = self.predict(data)
        return {
            "y_predict": y_predict, 
            "score": roc_auc_score(y_true=y_true, 
                                   y_score=y_predict),  # ROC AUC
            "average_precision_score": average_precision_score(y_true=y_true, 
                                                               y_score=y_predict),  # average precision
            "brier_score_loss": brier_score_loss(y_true=y_true, 
                                                 y_prob=y_predict)  # Brier score
        }
        '''
        return roc_auc_score(y_true=self.get_y_from_data(data), 
                             y_score=self.model.predict_proba(self.get_X_from_data(data))[:, 1])  # ROC AUC
        return roc_auc_score(y_true=self.get_y_from_data(data), 
                             y_score=self.model.decision_function(self.get_X_from_data(data)))  # ROC AUC
        '''
    



# Logistic Regression model (scikit-learn library)
class LogRegrs(ClassificationModel):
    def __init__(self, name, penalty, C, l1_ratio, class_weight, seed):
        super().__init__(name)
        self.model = LogisticRegression(penalty=penalty, C=C, l1_ratio=l1_ratio, class_weight=class_weight, solver="saga", random_state=seed)


    # This function saves the coefficients and odds ratio table
    def save_interpretation(self, data, out_path, dpi):
        X = self.get_X_from_data(data)
        #y = self.get_y_from_data(data)
        coefficients = self.model.coef_[0]
        odds_ratios = np.exp(coefficients)

        pd.DataFrame({'Coefficient': coefficients, 'Odds Ratio': odds_ratios},
                     index=X.columns).sort_values(by="Coefficient", ascending=False).to_csv(out_path + ".csv")




# Logistic Regression model (statsmodels library)
class LogRegrsSM(ClassificationModel):
    def __init__(self, name, alpha):
        super().__init__(name)
        self.alpha = alpha


    # This function fits the model on X (data with target)
    def fit(self, data):
        self.model = sm.Logit(self.get_y_from_data(data), sm.add_constant(self.get_X_from_data(data))).fit_regularized(alpha=self.alpha)


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        return self.model.predict(sm.add_constant(self.get_X_from_data(data)))


    '''
    # This function predicts on X (data with target), returning the ground truth, the prediction, and the ROC AUC score
    def score(self, data):
        return roc_auc_score(y_true=self.get_y_from_data(data), 
                             y_score=self.model.predict(sm.add_constant(self.get_X_from_data(data))))  # ROC AUC
    '''


    # This function saves the coefficients and confidence intervals table
    def save_interpretation(self, data, out_path, dpi):
        pd.read_html(self.model.summary().tables[1].as_html(), header=0, index_col=0)[0].to_csv(out_path + ".csv")




# Naive Bayes model (scikit-learn library)
class NaiveBayes(ClassificationModel):
    def __init__(self, name):
        super().__init__(name)
        self.model = GaussianNB()




# AdaBoost model (scikit-learn library)
class AdaBoost(ClassificationModel):
    def __init__(self, name, n_estimators, learning_rate, seed):
        super().__init__(name)
        self.model = AdaBoostClassifier(n_estimators=n_estimators, learning_rate=learning_rate, random_state=seed)


    # This function saves the Gini feature importances
    def save_interpretation(self, data, out_path, dpi):
        pd.DataFrame({'Gini feature importance': self.model.feature_importances_},
                     index=self.get_X_from_data(data).columns).sort_values(by="Gini feature importance", ascending=False).to_csv(out_path + ".csv")




 # XGBoost classification model (xgboost library)
class XGBoostClf(ClassificationModel):
    def __init__(self, name, n_estimators, max_depth, subsample, learning_rate, reg_lambda, reg_alpha, seed):
        super().__init__(name)
        self.model = XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, subsample=subsample, 
                                   learning_rate=learning_rate, reg_lambda=reg_lambda, reg_alpha=reg_alpha, 
                                   objective="binary:logistic", random_state=seed, seed=seed)
        

    # This function saves the feature importances
    def save_interpretation(self, data, out_path, dpi):
        pd.DataFrame({'Feature importance': self.model.feature_importances_},
                     index=self.get_X_from_data(data).columns).sort_values(by="Feature importance", ascending=False).to_csv(out_path + "_sklearnFeatureImportance.csv")
        
        xgboost.plot_importance(self.model)
        plt.savefig(out_path + "_xgboostFeatureImportance.png", dpi=dpi, bbox_inches='tight')
        plt.close()




## Survival object (methods work for models from scikit-survival library)
class SurvivalModel(PredictionModel):
    def __init__(self, name):
        super().__init__(name)
        self.type = "survival"


    # This function returns y (target) from data with target
    def get_y_from_data(self, data):
        return data[['E_target', 'T_target']].to_records(index=False, column_dtypes={'E_target': bool, 'T_target': int})


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        return 1 / self.model.predict(self.get_X_from_data(data))  # 1/risk_score


    # This function predicts on X (data with target), returning the prediction and the Harrell's concordance index
    def score(self, data):
        event_observed = self.get_etarget_from_data(data)
        event_times = self.get_ttarget_from_data(data)
        y_predict = self.predict(data)
        return {
            "y_predict": y_predict, 
            "score": c_index_lifelines(event_times=event_times, 
                                       predicted_scores=y_predict,  # expected lifetime (or monotonic transform, see https://stats.stackexchange.com/questions/352183/use-median-survival-time-to-calculate-cph-c-statistic)
                                       event_observed=event_observed)
        }
        #return self.model.score(self.get_X_from_data(data), self.get_y_from_data(data))  # concordance index




# Cox Proportional Hazards model (lifelines library)
class Cox(SurvivalModel):
    def __init__(self, name, penalizer, l1_ratio):
        super().__init__(name)
        self.model = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)


    # This function fits the model on X (data with target)
    def fit(self, data):
        self.model.fit(data, duration_col='T_target', event_col='E_target')
        self.model.check_assumptions(data, p_value_threshold=0.05)  # check proportional hazards assumption


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        return self.model.predict_expectation(data)  # expected lifetime


    '''
    # This function predicts on X (data with target), returning the ground truth, the prediction, and the Harrell's concordance index
    def score(self, data):
        return c_index_lifelines(event_times=data['T_target'],
                                 predicted_scores=self.model.predict_expectation(data),  # expected lifetime
                                 event_observed=data['E_target'])
    '''
    

    # This function saves the hazard ratio plot
    def save_interpretation(self, data, out_path, dpi):
        print('\n')
        self.model.print_summary()
        self.model.plot()
        plt.savefig(out_path + ".png", dpi=dpi, bbox_inches='tight')
        plt.close()


    # This function plots and saves the model calibration curves
    def save_calibration(self, data, out_path, dpi):
        times = self.get_ttarget_from_data(data).copy()
        # Lower and upper time extremes for calibration (based on quantiles)
        low = int(np.percentile(times, 2.5))  #int(min(times) + 0.5 * np.std(times))
        high = int(np.percentile(times, 97.5))  #int(max(times) - 0.5 * np.std(times))
        n = 10  # number of desired calibration plots
        os.makedirs(out_path, exist_ok=True)
        for time in range(low, high, (high - low) // n):
            survival_probability_calibration(model=self.model, df=data, t0=time)
            plt.savefig(os.path.join(out_path, 'calibration_' + str(time) + '.png'), dpi=dpi)
            plt.close()




# DeepSurv model (pysurvival library)
class DeepSurv(SurvivalModel):
    def __init__(self, name, structure, lr, num_epochs, dropout, batch_normalization):
        super().__init__(name)
        self.model = NonLinearCoxPHModel(structure=structure)
        self.lr = lr
        self.num_epochs = num_epochs
        self.dropout = dropout
        self.batch_normalization = batch_normalization


    # This function fits the model on X (data with target)
    def fit(self, data):
        self.model.fit(X=self.get_X_from_data(data), T=self.get_ttarget_from_data(data), E=self.get_etarget_from_data(data),
                       init_method='glorot_uniform', optimizer='adam', lr=self.lr, num_epochs=self.num_epochs, 
                       dropout=self.dropout, batch_normalization=self.batch_normalization)
        

    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        return 1 / self.model.predict_risk(self.get_X_from_data(data))  # 1/risk_score
        

    '''
    # This function predicts on X (data with target), returning the ground truth, the prediction, and the Harrell's concordance index
    def score(self, data):
        #return c_index_pysurvival(model=self.model, X=self.get_X_from_data(data), T=data['T_target'], E=data['E_target'])
        return c_index_lifelines(event_times=data['T_target'], 
                                 predicted_scores=1/self.model.predict_risk(self.get_X_from_data(data)),  # expected lifetime (or monotonic transform, see https://stats.stackexchange.com/questions/352183/use-median-survival-time-to-calculate-cph-c-statistic)
                                 event_observed=data['E_target'])
    '''




# DeepHit model (pycox library)
class DeepHit(SurvivalModel):
    def __init__(self, name, structure, lr, num_epochs, dropout, batch_normalization, num_durations, seed):
        super().__init__(name)
        np.random.seed(seed)
        _ = torch.manual_seed(seed)
        self.model = None  # model can be initialized only after knowing the input dimension
        self.lr = lr
        self.num_epochs = num_epochs
        self.dropout = dropout
        self.batch_normalization = batch_normalization
        self.num_durations = num_durations

        self.num_nodes = [x["num_units"] for x in structure]
        activations = {'ReLU': torch.nn.ReLU, 'LeakyReLU': torch.nn.LeakyReLU}  # dictionary of possible activation functions {string: torch}
        self.activation = activations[structure[0]["activation"]]


    # This function fits the model on X (data with target)
    def fit(self, data):
        # DeepHit is a discrete-time method: continuous-time data is discretized on self.num_durations steps
        labtrans = DeepHitSingle.label_transform(self.num_durations)  # label transforms
        get_target = (lambda df: (df['T_target'].to_numpy(dtype='float32'), df['E_target'].to_numpy(dtype='float32')))

        X = self.get_X_from_data(data).to_numpy(dtype='float32')
        y = labtrans.fit_transform(*get_target(data))  # target discretization
        #val = (x_val, y_val)
        #y_val = labtrans.transform(*get_target(df_val))
        #durations_test, events_test = get_target(df_test)  # no need to transform the test labels

        # Neural network structure
        net = tt.practical.MLPVanilla(in_features=X.shape[1], num_nodes=self.num_nodes, out_features=labtrans.out_features, 
                                      batch_norm=self.batch_normalization, dropout=self.dropout, 
                                      activation=self.activation, w_init_=(lambda w: torch.nn.init.xavier_uniform_(w)))
        
        # DeepHit model
        # alpha controls the linear combination between negative log-likelihood and ranking loss (alpha=1 only negative log-likelihood, alpha=0 pure ranking loss)
        # sigma is a parameter used by the ranking loss
        self.model = DeepHitSingle(net, tt.optim.Adam, alpha=0.2, sigma=0.1, duration_index=labtrans.cuts)
        self.model.optimizer.set_lr(self.lr)  # learning rate

        batch_size = 256
        #callbacks = [tt.callbacks.EarlyStopping()]
        log = self.model.fit(X, y, batch_size, self.num_epochs)#, callbacks, val_data=val)
        #_ = log.plot()


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        surv = self.model.interpolate(10).predict_surv_df(self.get_X_from_data(data).to_numpy(dtype='float32')).T  # interpolated survival estimates: step function over the 10 x self.num_durations discretization steps
        return surv.median(axis=1).values  # median survival


    '''
    # This function predicts on X (data with target), returning the ground truth, the prediction, and the Harrell's concordance index
    def score(self, data):
        surv = self.model.interpolate(10).predict_surv_df(self.get_X_from_data(data).to_numpy(dtype='float32')).T  # interpolated survival estimates: step function over the 10 x self.num_durations discretization steps
        return c_index_lifelines(event_times=data['T_target'], 
                                 predicted_scores=surv.median(axis=1),  # expected lifetime: median survival
                                 event_observed=data['E_target'])
    '''




# Random Survival Forest model (scikit-survival library)
class RandomSurvForest(SurvivalModel):
    def __init__(self, name, n_estimators, min_samples_split, min_samples_leaf, max_samples, max_features, seed):
        super().__init__(name)
        self.seed = seed
        self.model = RandomSurvivalForest(n_estimators=n_estimators,
                                          min_samples_split=min_samples_split, 
                                          min_samples_leaf=min_samples_leaf,
                                          max_samples=max_samples,
                                          max_features = max_features,
                                          random_state=self.seed)


    # This function saves the permutation feature importance table
    def save_interpretation(self, data, out_path, dpi):
        X = self.get_X_from_data(data)
        y = self.get_y_from_data(data)
        result = permutation_importance(self.model, X, y, n_repeats=10, random_state=self.seed)
        pd.DataFrame({k: result[k] for k in ("importances_mean", "importances_std")}, 
                     index=X.columns).sort_values(by="importances_mean", ascending=False).to_csv(out_path + ".csv")




# XGBoost survival model (xgboost library)
class XGBoostSurv(SurvivalModel):
    def __init__(self, name, n_estimators, max_depth, subsample, learning_rate, reg_lambda, reg_alpha, seed):
        super().__init__(name)
        self.model = {"n_estimators": n_estimators, 
                      "max_depth": max_depth, 
                      "subsample": subsample, 
                      "learning_rate": learning_rate, 
                      "reg_lambda": reg_lambda, 
                      "reg_alpha": reg_alpha, 
                      "objective": "survival:aft", 
                      "random_state": seed, 
                      "seed": seed}
        

    # This function returns data in the format required by the xgboost library
    def get_data(self, data):
        # xgboost library for survival analysis requires two arrays for targets: lower-bounds and upper-bounds
        # For subjects with the event (data["E_target"] == 1), lower- and upper-bounds coincide
        # For subjects without the event (data["E_target"] == 0), upper-bound is infinite (right censoring)
        X = data.copy()  # structure to create upper-bounds
        X["upper_bound"] = np.inf  # upper-bound set to infinite (right censoring) for everybody
        X.loc[X["E_target"] == 1, "upper_bound"] = X.loc[X["E_target"] == 1, "T_target"]  # upper-bound shifted to lower-bound for subjects with the event

        ddata = xgboost.DMatrix(self.get_X_from_data(data))
        ddata.set_float_info("label_lower_bound", X["T_target"])
        ddata.set_float_info("label_upper_bound", X["upper_bound"])
        return ddata
        

    # This function fits the model on X (data with target)
    def fit(self, data):
        self.model = xgboost.train(self.model, self.get_data(data))


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        return self.model.predict(self.get_data(data))  # expected lifetime


    '''
    # This function predicts on X (data with target), returning the ground truth, the prediction, and the Harrell's concordance index
    def score(self, data):
        return c_index_lifelines(event_times=data['T_target'],
                                 predicted_scores=self.model.predict(self.get_data(data)),  # expected lifetime
                                 event_observed=data['E_target'])
    '''
        

    # This function saves the feature importances
    def save_interpretation(self, data, out_path, dpi):
        xgboost.plot_importance(self.model)
        plt.savefig(out_path + ".png", dpi=dpi, bbox_inches='tight')
        plt.close()




## Clustering object (methods work for models from scikit-learn library)
class ClusteringModel(PredictionModel):
    def __init__(self, name, seed):
        super().__init__(name)
        self.type = "clustering"
        self.seed = seed


    # This function returns y (target) from data with target
    def get_y_from_data(self, data):
        #return data['E_target']
        return self.get_etarget_from_data(data)


    # This function returns the predictions on X (data with target) by the fitted model
    def predict(self, data):
        #return self.model.predict(self.get_X_from_data(data))
        return self.model.labels_
    

    # This function predicts on X (data with target), returning the ground truth, the prediction, and the Silhouette score (or None if only one cluster is identified)
    def score(self, data):
        y_predict = self.predict(data)
        return {
            "y_predict": y_predict, 
            "score": silhouette_score(X=self.get_X_from_data(data), labels=y_predict) if self.num_clusters() > 1 else None
        }
        '''
        return silhouette_score(X=self.get_X_from_data(data), labels=self.model.labels_) if self.num_clusters() > 1 else None
        '''
    

    # This function saves the clustering interpretation plot in 2D based on TSNE
    def save_interpretation(self, data, out_path, dpi):
        X_2d = TSNE(n_components=2, random_state=self.seed).fit_transform(self.get_X_from_data(data))
        ax = sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=self.model.labels_, size=self.get_y_from_data(data), style=self.get_y_from_data(data), legend=False)
        plt.title('Clustering - Full dataset (colors for clusters, size and style for target)')
        plt.savefig(out_path + '.png', dpi=dpi)
        plt.close()


    # This function returns the number of identified clusters
    def num_clusters(self):
        return len(np.unique(self.model.labels_))




# K-means model (scikit-learn library)
class Kmeans(ClusteringModel):
    def __init__(self, name, seed, n_clusters):
        super().__init__(name, seed)
        self.model = KMeans(n_clusters=n_clusters, random_state=self.seed)




# DBSCAN model (scikit-learn library)
class Dbscan(ClusteringModel):
    def __init__(self, name, seed, eps, min_samples):
        super().__init__(name, seed)
        self.model = DBSCAN(eps=eps, min_samples=min_samples)
