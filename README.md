# mmid
Multi-Modal Integration and Downstream analyses for healthcare analytics



## Getting started

### Requirements
Python 3.7

### Installation

```bash
# Create a conda environment (recommended)
conda create -n mmid python=3.7
conda activate mmid

# Install mmid
pip install git+https://github.com/andmarver/mmid
```



## Data format

### Configuration files
*mmid* relies on two YAML configuration files:
* A **data configuration** file, where the user inserts details on the modality datasets (features to consider, number of factors in the integration, ...)
    * [data configuration example](config/data_config.yml)
* A **model configuration** file, where the user selects the integration and downstream algorithms (and their hyperparameters) for the analysis
    * [model configuration example](config/model_config.yaml)

### Input datasets
*mmid* expects the following main input datasets:
* One or more **modality** datasets (csv), each one containing features from a specific data source
    * One row per subject
    * One column per feature (feature name must not contain the substring `_target`)
        * Categorical feature name must start with the prefix `CAT_` and be in a number format (e.g., 0/1 allowed, A/B/C not allowed)
    * `uid` feature (mandatory) for unique integer subject identifiers
* A **cohort** dataset (csv) describing the cohort for downstream analyses, with the following structure (feature name must not contain the substring `_target` and must contain the prefix `CAT_` when categorical):

| Feature | Format | Description | Example |
| ------- | ------ | ----------- | ------- |
| `uid` | Integer | Unique subject identifier | 123456 |
| `DOB` | yyyy-mm | Date of birth | 1998-06 |
| `Assessment_date` **(feature name can be changed)** | yyyy-mm-dd | Initial observation date | 2026-03-20 |
| `CAT_baselineEvent` | Binary | 1 if the subject experienced a baseline event (e.g., a cardiovascular disease) that implies exclusion from downstream analyses if happened before baseline, 0 otherwise | 1 |
| `baselineEvent_date` | yyyy-mm-dd | Date of the baseline event (blank when `CAT_baselineEvent` is 0) | 2026-01-01 |
| `CAT_endpointEvent` | Binary | 1 if the subject experienced the target event (e.g., coronary artery disease) | 1 |
| `endpointEvent_date` | yyyy-mm-dd | Date of the target event  (blank when `CAT_endpointEvent` is 0) | 2026-03-27 |
| `CAT_Exit` | Binary | 1 if the subject early exited the observation study, 0 if observed until the end of the study | 0 |
| `Exit_date` | yyyy-mm-dd | Date when the subject exited the observation study (blank when `CAT_Exit` is 0) | |
| `CAT_Death` | Binary | 1 if the subjectt died, 0 if alive | 0 |
| `Death_date` | yyyy-mm-dd | Date of subject's death (blank when `CAT_Death` is 0) | |
| `CAT_Sex` **(optional)** | Binary | 1 for males, 0 for females | 0 |


### Optional inputs
Users can optionally specify:
* Subjects who **withdrew** from the study and should thus be excluded from analyses (text file with one unique integer subject identifier per line, and no header)
* **Genetic kinships** between study participants (csv), with the following structure:

| Feature | Format | Description | Example |
| ------- | ------ | ----------- | ------- |
| `uid` | Integer | Unique subject identifier | 123456 |
|`Genetic_kinship_to_other_participants` | Binary | 1 if subject has genetic kinship with at least another study participant, 0 otherwise | 1 |
