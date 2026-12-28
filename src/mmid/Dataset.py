import pandas as pd
import datetime
from sklearn.model_selection import train_test_split

from .utils import *


# Dataset (generic)
class Dataset:
    def __init__(self, in_path, covariate_columns, withdrawals_path):
        self.df = pd.read_csv(in_path, index_col='uid')  # import dataset
        self.cov = covariate_columns
        self.withdrawals_path = withdrawals_path
        self.drop_withdrawals()
        print('\n\n\n\n\n Dataset loaded successfully (optional additional details immediately below)')


    # This function performs standard scaling
    def scale(self):
        self.df, _ = std_scale(df=self.df.copy())


    # This function returns the dataset
    def get_df(self):
        return self.df
    

    # This function returns the covariates to be analyzed
    def get_cov(self):
        return self.cov


    # This function returns the participants' identifiers of the dataset as a list
    def get_uids(self):
        return list(self.df.index)

    
    # This function drops the withdrawals from the dataset
    def drop_withdrawals(self):
        if self.withdrawals_path:
            w = set(pd.read_csv(self.withdrawals_path, header=None)[0].to_list())  # set of withdrawal individuals
            #self.df = self.df.drop(set(self.df.index).intersection(w))  # remove withdrawals
            self.df, _ = self.drop_subjects(uids_drop=w)  # remove withdrawals


    # This function returns the dataset after dropping the passed individuals, and the corresponding dropped part
    def drop_subjects(self, uids_drop):
        uids_drop = set(self.df.index).intersection(set(uids_drop))
        df_keep = self.df.drop(uids_drop)  # remove the passed individuals
        df_dropped = self.df.loc[list(uids_drop), :].copy()  # dataset of the passed individuals
        return df_keep, df_dropped





### Prediction factors (single dataset)
class Predictor(Dataset):
    def __init__(self, in_path, covariate_columns, withdrawals_path, remove_vif_features_threshold, n_factors, type, downstream_uids):
        super().__init__(in_path, covariate_columns, withdrawals_path)
        print('---------- PREDICTOR', in_path)
        """
        if covariate_columns is None:  # if None, all the covariates must be considered
            self.cov = self.df.columns
        """
        self.n_factors = n_factors  # store number of factors for subsequent analyses
        self.type = type  # store dataset type (continuous, binary, count)

        print('Done!')
        print('Number of total subjects in the predictor:', len(self.df))
        
        self.df, self.df_downstream = self.drop_subjects(uids_drop=downstream_uids)
        print('Number of subjects in the predictor reserved for integration:', len(self.df))
        print('Number of subjects in the predictor reserved for downstream task:', len(self.df_downstream))

        if remove_vif_features_threshold >= 1.0:
            print("\n")
            # Features to keep afer removing the ones with high VIF, fitting on the integration dataset
            col_keep_vif = remove_high_vif_features(X=self.df.copy(), threshold=remove_vif_features_threshold)
            # Apply on the integration and downstream datasets
            self.df = self.df[col_keep_vif]
            self.df_downstream = self.df_downstream[col_keep_vif]

        if covariate_columns is None:  # if None, all the covariates must be considered
            self.cov = self.df.columns


    # This function returns the dataset reserved for the downstream task
    def get_df_downstream(self):
        return self.df_downstream


    # This function returns the number of factors for subsequent analyses
    def get_n_factors(self):
        return self.n_factors
    

    # This function returns the dataset type for subsequent analyses
    def get_type(self):
        return self.type





### Cohort data
class Cohort(Dataset):
    def __init__(self, in_path, covariate_columns, withdrawals_path, optimal_baseline, baseline_field, end_study, downstream_keep_size, seed):
        super().__init__(in_path, covariate_columns, withdrawals_path)
        print('---------- COHORT DATA')
        self.seed = seed
        #self.baseline_field = baseline_field
        if optimal_baseline:  # set baseline field to the last visit
            self.baseline_field = "Optimal_baseline_date"
            self.df[self.baseline_field] = self.df[baseline_field].apply(max_with_nan, axis=1)
        else:  # single baseline
            self.baseline_field = baseline_field
        self.quality_control()  # QC
        self.age_at_baseline()  # age at baseline
        self.df['EndStudy_date'] = end_study  # end of study columns: useful censoring date for subjects not having anything at all

        # Time-to-event
        columns_to_days = ['CAT_endpointEvent', 'CAT_Exit', 'CAT_Death', 'CAT_EndStudy']  # calculate days from baseline field
        for col in columns_to_days:
            col = col.split('_')[1]
            self.df[col + '_days'] = pd.to_datetime(self.df[col + '_date'], format='%Y-%m-%d') - pd.to_datetime(self.df[self.baseline_field], format='%Y-%m-%d')

        # Set endpoint E=1 for subjects who had the event; otherwise, E=0
        self.df['E_target'] = self.df['endpointEvent_days'].map(lambda x: 1 if x is not None and x>=datetime.timedelta(days=0) else 0)
        # x>=datetime.timedelta(days=0) is a check that the event happened after baseline; if not, E=0 (even if subjects should be already excluded from the dataset - QC postcondition)
        self.df['T_target'] = self.df[[x.split('_')[1] + '_days' for x in columns_to_days]].apply(min_with_nan, axis=1)
        assert len(self.df[self.df['T_target'] < datetime.timedelta(days=0)]) == 0  # sanity check: no subjects with T<0
        # Some subjects may have had the event after the censoring date; just setting their event to 0, because they were event-free at censoring
        self.df.loc[(self.df['E_target'] == 1) & (self.df['endpointEvent_days'] > self.df['T_target']), 'E_target'] = 0

        self.preprocessing()
        self.cov = self.cov + ['E_target', 'T_target']

        print('Done!')
        print('Number of total cohort subjects:', len(self.df))

        self.filter_downstream(downstream_keep_size=downstream_keep_size)
        print('Number of cohort subjects, excluding the ones reserved for integration:', len(self.df))

    
    # This function performs some quality control steps to the loaded cohort data
    def quality_control(self):
        # No individual with event before the baseline
        self.df = self.df[(self.df['CAT_baselineEvent'] == 0) | (self.df['baselineEvent_date'] > self.df[self.baseline_field])]
        assert len(self.df[(self.df['CAT_baselineEvent'] == 1) & (self.df['baselineEvent_date'] <= self.df[self.baseline_field])]) == 0

        # Remove subjects with missing baseline_field (no visit at the selected baseline)
        self.df = self.df.dropna(subset=[self.baseline_field])

        # Remove subjects with invalid data
        sub_remove = set()
        sub_remove.update(set(self.df[self.df['endpointEvent_date'] < self.df[self.baseline_field]].index))  # event before baseline
        sub_remove.update(set(self.df[self.df['Exit_date'] < self.df[self.baseline_field]].index))  # exited before baseline
        sub_remove.update(set(self.df[self.df['Death_date'] < self.df[self.baseline_field]].index))  # died before baseline
        print('Removing', len(sub_remove), 'not valid subjects')
        self.df = self.df.drop(index=sub_remove)

    
    # This function includes in the dataset the age at baseline for every subject
    def age_at_baseline(self):
        for sub in self.df.index:  # iterate over subjects
            year_birth, month_birth = self.df.loc[sub, 'DOB'].split('-')
            year_baseline, month_baseline, day_baseline = self.df.loc[sub, self.baseline_field].split('-')
            self.df.loc[sub, 'Age_at_baseline'] = calculate_age(year1=int(year_birth), month1=int(month_birth), day1=15, 
                                                                year2=int(year_baseline), month2=int(month_baseline), day2=int(day_baseline))


    # This function performs some preprocessing steps to the cohort data
    def preprocessing(self):
        #self.df = self.df.dropna()  # only subjects with non-missing information (no imputation)
        self.df['T_target'] = self.df['T_target'].map(lambda x: days_to_months(x.days))  # time-to-event in months


    # This function filters the full cohort data to the one potentially entering the downstream task; the rest of the cohort is reserved for integration
    def filter_downstream(self, downstream_keep_size):
        self.df, _ = train_test_split(self.df, train_size=downstream_keep_size, random_state=self.seed, stratify=self.df['E_target'])
