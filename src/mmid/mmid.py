import yaml

from .IntegrationRiskAnalysis import *


# TODO Update examples
def mmid(config_data, config_model, cohort_path, cohort_file, end_study_date, out_path, 
         cohort_cov="", baseline_field="Assessment_date", optimal_baseline=False, 
         cohort_integration_size=0.2, 
         latent_impute=False, 
         years_risk_classification=5, 
         feature_selection_classification=False, 
         withdrawals=None, genetic_kinship=None, genetic_kinship_exclude=False, 
         remove_vif_features_threshold=0.0, 
         scaling=True, n_folds=5, test_size=0.2, 
         analysis_tag="test", log_path=None, dpi=300, seed=42):
                    
    if len(cohort_cov) == 0:
            cohort_cov = []
    else:
        cohort_cov = cohort_cov.split(',')
    
    baseline_field = baseline_field.split(',')
    if len(baseline_field) == 1:  # single baseline
        baseline_field = baseline_field[0]
        if optimal_baseline:
            raise Exception("Single baseline and optimal selection criteria set: make sure to either set optimal_baseline=False (for single baseline) or specify multiple baselines in baseline_field (for multiple baselines and optimal selection criteria).")
    elif (len(baseline_field) > 1) and (not(optimal_baseline)):  # multiple baselines, but no optimal selection
        raise Exception("Multiple baselines without setting optimal selection criteria: make sure to set optimal_baseline=True.")
    
    args = locals()

    config_data_args = process_config(config_data)
    config_model_args = process_config(config_model)

    analyzer = IntegrationRiskAnalysis(args=args, 
                                       config_data_args=config_data_args, 
                                       integration_args=config_model_args["integration"], 
                                       prediction_args=config_model_args["prediction"])
    analyzer.fit_predict()
    analyzer.save_results()


def process_config(in_path):
    with open(in_path, "r") as stream:
        return yaml.safe_load(stream)
