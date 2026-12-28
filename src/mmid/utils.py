import os
import pandas as pd
import numpy as np
import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.stats.outliers_influence import variance_inflation_factor


# This function returns standard-scaled dataset and test set
# Categorical attributes, marked by the presence of 'CAT_', remain unchanged
# Targets, marked by the presence of '_target', remain unchanged
def std_scale(df, df_test=None):
    # Standardize each column independently (x_std = (x - mean) / std_dev)
    ct = ColumnTransformer(transformers=[('std_scaler', StandardScaler(), [x for x in df.columns if not(('CAT_' in x) or ('_target' in x))])], 
                           remainder='passthrough', sparse_threshold=0, verbose_feature_names_out=False)
    ct.fit(df)  # fit scaler to data
    df_ = pd.DataFrame(ct.transform(df), 
                       index=df.index, 
                       columns=ct.get_feature_names_out())  # scale dataset
    df_test_ = df_test if df_test is None else pd.DataFrame(ct.transform(df_test), 
                                                            index=df_test.index, 
                                                            columns=ct.get_feature_names_out())  # scale test set
    return df_, df_test_


# This function calculates the Variance Inflation Factors (VIFs) of a dataset
def calculate_vif(X):
    vif = pd.DataFrame()
    vif["feature"] = X.columns
    vif["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
    return vif


# This function returns the features to keep after iteratively removing collinear ones with VIF>threshold
def remove_high_vif_features(X, threshold=10.0):
    X, _ = std_scale(df=X)  # standardize prior to VIF removal (best practice)
    print(f"Iteratively removing features with Variance Inflation Factor >{threshold}")
    while True:
        vif = calculate_vif(X)
        max_vif = vif["VIF"].max()
        if max_vif > threshold:
            max_vif_feature = vif.loc[vif["VIF"] == max_vif, "feature"].values[0]
            X = X.drop(columns=[max_vif_feature])
            print(f"Removed feature: {max_vif_feature} with VIF: {max_vif}")
        else:
            break
    print("Done!")
    return X.columns


# This function performs PCA on a dataset
def principal_components(df, df_transform, n_comp, name, seed, out_path, dpi):
    df_ = (df - df.mean()) / df.std()  # standardize prior to PCA (usual step)
    df_transform_ = (df_transform - df.mean()) / df.std()  # standardize prior to PCA with training mean and variance (usual step)
    pc = PCA(n_components=n_comp, random_state=seed).fit(df_)  # fit PCA
    col_names = [name + '_PC' + str(i+1) for i in range(n_comp)]  # column names for dataset of principal components
    print('% variance explained by PCA with' , n_comp, 'components:', np.sum(pc.explained_variance_ratio_) * 100, '% (', name, ')')  # % explained variance
    for i in range(n_comp):
        print('(PC', i+1, 'explained variance:', pc.explained_variance_ratio_[i] * 100, '%)')
    print('\n')

    # Plot and save interpretation of PCA
    pc_comp = pd.DataFrame(pc.components_, columns=df_.columns)  # how much each feature contributes to principal components
    pc_comp.rename(index=(lambda x: name + '_PC' + str(x+1)), inplace=True)
    fig, ax = plt.subplots(figsize=(15,10))
    #ax = plt.subplot(111)
    sns.heatmap(pc_comp.transpose(), center=0., cmap='vlag', ax=ax, xticklabels=True, yticklabels=True)
    plt.title(name + ' PCA interpretation (based on weights) - from PCA fitting')
    out_path = os.path.join(out_path, 'PCA_interpretation')
    os.makedirs(out_path, exist_ok=True)
    plt.savefig(os.path.join(out_path, name + '_pca.png'), dpi=dpi, bbox_inches='tight')
    plt.close()

    df__ = pd.DataFrame(data=pc.transform(df_), index=df.index, columns=col_names)  # transform training dataset
    df_transform__ = pd.DataFrame(data=pc.transform(df_transform_), index=df_transform.index, columns=col_names)  # transform downstream dataset
    return df__, df_transform__


# This function returns the minimum value of a series that includes also None
def min_with_nan(series):
    s = series.dropna()
    if len(s) == 0:  # all items were None
        raise Exception('Missing items')
    else:  # get the minimum in the version without None
        return min(s)
    

# This function returns the maximum value of a series that includes also None
def max_with_nan(series):
    s = series.dropna()
    if len(s) == 0:  # all items were None
        raise Exception('Missing items')
    else:  # get the maximum in the version without None
        return max(s)


# This function returns the years (int) between year1-month1-day1 (past) and year2-month2-day2 (future)
def calculate_age(year1, year2, month1, month2, day1, day2):
    # year2-month2-day2 must be in the future with respect to year1-month1-day1: year2-month2-day2 > year1-month1-day1
    assert datetime.date(year=year2, month=month2, day=day2) > datetime.date(year=year1, month=month1, day=day1)

    age_in_years = year2 - year1
    if month2 < month1:
        return age_in_years - 1
    elif month2 == month1:
        if day2 < day1:
            return age_in_years - 1
    return age_in_years


# This function converts days to months
def days_to_months(days):
    return days // 30 + 1


# This function returns the union of the indices of an iterable of dataframes (df_iterable)
def get_union_index(df_iterable):
    out = set()  # to be returned (empty at initialization)
    for df in df_iterable:  # iterate over the dataframes
        out = out.union(df.index)  # union of current dataframe's index
    return out


# This function returns True if only one key has "use: True", False otherwise (used for method configuration)
def is_method_unique(x):
    count = 0  # counter for "use: True"
    for method in x.keys():  # iterate over methods
        if x[method]["use"]:
            count = count + 1  # +1 if current method is in use
    return True if count==1 else False


# This function returns the first key having "use: True" (used for method configuration)
def get_unique_method(x):
    for method in x.keys():  # iterate over methods
        if x[method]["use"]:
            return method


# This function returns the unique method configured for a certain analysis, if existing; if not, it raises an exception
def get_config_model(config_model_type):
    if is_method_unique(config_model_type):
        return get_unique_method(config_model_type)
    else:
        raise Exception("Invalid model configuration file: make sure to have one and only one method in use.")
