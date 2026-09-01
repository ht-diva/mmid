### This script shows how to use the mmid Python package
### The script (partially) replicates the analyses presented in https://doi.org/10.48550/arXiv.2604.08334 with mockup datasets

import os
from mmid.mmid import mmid




if __name__ == "__main__":
    
    ### Set useful paths
    config_path = "config"
    config_data_path = os.path.join(config_path, "data")  # path for data configuration files
    config_model_path = os.path.join(config_path, "model")  # path for model configuration files
    cohort_path = os.path.join("input", "cohort_data")  # path for cohort datasets
    out_path = os.path.join("output")  # output path (where mmid stores the results)


    ### Set mmid arguments

    # Cohort files
    aa_cohort = os.path.join("aa", "aa_cohort.csv")
    cad_cohort = os.path.join("cad", "cad_cohort.csv")
    cohort_files = (cad_cohort, aa_cohort, aa_cohort, aa_cohort, aa_cohort)  # locations of cohort files inside cohort_path

    # Configuration files
    cfg_data_files = ("mri_geno_ecg_", "mri_geno_ecg_", "ecg_", "mri_ecg_", "mri_ecg_")  # data config
    cfg_model_files = ("ajive_cox", "ajive_logregrs", "pca_logregrs", "mofa_logregrssm", "mofa_logregrssm")  # model config

    # Solving missingness in the cross-modal latent space
    latent_imputes = (False, False, False, True, False)



    ### Iterate over arguments and run analyses with mmid
    # Analyses:
    # (1) Coronary artery disease time-to-event prediction with imaging, genetic, and electrocardiogram data integrated with AJIVE
    # (2) Atrial arrhythmia classification with imaging, genetic, and electrocardiogram data integrated with AJIVE
    # (3) Atrial arrhythmia classification using only electrocardiogram data (with PCA)
    # (4) Atrial arrhythmia classification integrating imaging and electrocardiogram data with MOFA+, and solving missingness in the cross-modal latent space
    # (5) Atrial arrhythmia classification integrating imaging and electrocardiogram data with MOFA+, without solving missingness in the cross-modal latent space
    for cohort_file, cfg_data_file, cfg_model_file, latent_impute in zip(cohort_files, 
                                                                         cfg_data_files, 
                                                                         cfg_model_files, 
                                                                         latent_imputes):

        ### Arguments for the current run
        config_data = os.path.join(config_data_path, cfg_data_file + ".yml")  # data config full path
        config_model = os.path.join(config_model_path, cfg_model_file + ".yaml")  # model config full path
        analysis_tag = cfg_data_file + "_" + cfg_model_file + (("_imputation" if latent_impute else "_NOimputation") 
                                                               if cfg_model_file.startswith("mofa_") 
                                                               else "")  # analysis tag computed from configs and cross-modal imputation

        ### Run analysis
        mmid(config_data=config_data, 
             config_model=config_model, 
             cohort_path=cohort_path, 
             cohort_file=cohort_file, 
             end_study_date="2025-12-31", 
             out_path=out_path, 
             latent_impute=latent_impute, 
             years_risk_classification=5,  # ignored if the task is not classification
             n_folds=10, 
             test_size=0.2, 
             analysis_tag=analysis_tag)


### Results are saved in out_path: check them there!
        