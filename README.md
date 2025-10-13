# Clinical-T5: A Comparative Model for Intensive Care Unit Readmission Prediction Risk from Clinical Notes 
John Ngechu (john.ngechu@dkut.ac.ke) 

## Abstract
Readmissions to the intensive care unit (ICU) pose a serious problem in healthcare, linked to high costs, resource depletion, and heightened morbidity and mortality. Accurate prediction of ICU readmissions is vital for improving resource allocation, reducing costs, and enhancing patient care. Traditional machine learning (ML) models rely on organized data like demographics and lab results, but they often overlook the nuanced semantics and context in clinical notes. This research investigates the application of Clinical-T5, a generative transformer model, to predict ICU readmission risk based on clinical notes. Fine-tuned on de-identified MIMIC-III dataset, including both early and discharge notes, Clinical-T5 employs an attention-based pooling mechanism to generate fixed-length sequence representations, capturing the evolving nature of patient data. An evaluation of the model's performance is conducted using AUROC, F1-score, and Recall at 80% precision, in comparison to ClinicalBERT and Flan-T5. Results demonstrate that Clinical-T5 outperforms Flan-T5 and shows competitive performance with ClinicalBERT, emphasizing its capability to enhance clinical decision-making. The findings indicate that generative models such as Clinical-T5 can enhance the early identification of high-risk ICU patients, providing a real-world example of precision medicine and optimizing healthcare resource management.

## Citation to the associated papers (Bibtex format): 
```
@article{huang2019clinicalbert,
  title={Clinicalbert: Modeling clinical notes and predicting hospital readmission},
  author={Huang, Kexin and Altosaar, Jaan and Ranganath, Rajesh},
  journal={arXiv preprint arXiv:1904.05342},
  year={2019}
}

@inproceedings{lu2022clinicalt5,
  title={ClinicalT5: A generative language model for clinical text},
  author={Lu, Qiuhao and Dou, Dejing and Nguyen, Thien},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2022},
  pages={5436--5443},
  year={2022}
}

```

## Link to the implementations of the paper’s repo: 
The publicly available code repository provided by the original paper’s authors can be found at https://github.com/kexinhuang12345/clinicalBERT , https://www.github.com/madhusivaraj/clinicalBERT and https://www.physionet.org/content/clinical-t5/1.0.0/.

## Dependencies:
Run the following command to install the necessary packages and libraries for all required dependencies:
```
pip3 install -r requirements.txt
```

## Data download instructions:
Clinical-T5 relies on the Medical Information Mart for Intensive Care III (MIMIC-III) dataset. To download the dataset, follow the instructions at https://mimic.mit.edu/docs/gettingstarted/.

1. Complete the required [CITI “Data or Specimens Only Research” course](https://www.citiprogram.org/index.cfm?pageID=154&icat=0&ac=0). Supplemental instructions found [here](https://eicu-crd.mit.edu/gettingstarted/access/).
2. Become a credentialed user on [PhysioNet](https://physionet.org/).
3. Navigate to the [MIMIC-III Clinical Database](https://physionet.org/content/mimiciii/1.4/) on PhysioNet.
4. Sign the data use agreement (DUA). Adherence to the terms of the DUA is paramount.
5. Download the data locally (6.2GB) or follow the tutorials for direct cloud access ([GCP BigQuery](https://mimic.physionet.org/tutorials/intro-to-mimic-iii-bq/); [AWS Athena](https://aws.amazon.com/blogs/big-data/perform-biomedical-informatics-without-a-database-using-mimic-iii-data-and-amazon-athena/)).

Note: We opted to download the data locally. The size of the MIMIC-III dataset zip file was 6.2GB.

## Preprocessing code + command: 
To preprocess the data and generate all necessary datasets (original and augmented) used for this project, run the following notebooks: ```./Clinical-T5-Preprocess.ipynb``` and ```./ablations/Data_Augmentation.ipynb```. The preprocessing script generates all files in the ```./data/``` directory, which has been omitted from this repo for privacy and file size restrictions.

Ensure that MIMIC-III's directory ```./physionet/``` is in the same relative path as this file. You will use the ```ADMISSIONS.csv and NOTEEVENTS.csv ``` files.

File system expected:

```
-data
  -2days
    -test.csv
  -3days
    -train.csv
    -val.csv
    -test.csv
  -5days
    -train.csv
    -val.csv
    -test.csv
  -7days
    -train.csv
    -val.csv
    -test.csv
  -aug_discharge
    -train.csv
  -aug_early
    -train.csv
  -discharge
    -train.csv
    -val.csv
    -test.csv
```
Data file is expected to have column "TEXT", "ID" and "Label" (Note chunks, Admission ID, Label of readmission).

## Clinical-T5 Weights
Use [this google link](https://www.physionet.org/content/clinical-t5/1.0.0/) to download pretrained Clinical-T5 models along with the model weights.

The following scripts presume a model folder that has following structure:
```
-model
	-added_tokens.json
  -config.json
  -pytorch_model.bin
  -special_tokens_map.json
  -spiece.model
  -tokenizer.json
  -tokenizer_config.json
```

## Flan-T5-base weights
One can directly use FLAN-T5 weights without finetuning the model:
```
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")

```

## Training and Evaluation notebooks:
To run the workflow, upload on your Kaggle account the zipped files containing the preprocessed clinical notes in the ```./data/```directory, and the Clinical-T5-LLM model. **Make sure these files remain private to comply with data and model usage agreements.** Model training and evaluation were performed on Kaggle Notebooks using a **P100 GPU**. One notebook is shared ```./notebooks/``` for each **major experiment** among the five experiment and within this major experiment, we conducted **four-six sub-experiments**, each corresponding to a different model and data configuration. 
**NOTE:** 
1. For all experiments conducted on all models, the runtime per epoch was in the range of 16-45 minutes. While data argumentation did not take long, training the model with the new data took longer per epoch, 45 minutes
2. The user is required to **create new notebooks** on their Kaggle enviroment for reconstruction following the example given per major experiment. While directory paths may vary across environments, it is necessary to update the notebook paths accordingly, as demonstrated below:   

### First Experiment: Model Performance with Discharge Summaries
**Example Notebook** Run all of the cells in the notebook ```first_experiment.ipynb``` (found in the ```./notebooks/``` directory) to run the models and reproduce our reported results.

This experiment contain four experiments:
1. Using **Clinical-T5-Base**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

2. Using **Clinical-T5-Sci**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Sci```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

3. Using **Clinical-T5-Scratch**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Scratch```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

4. Using **Google Flan-T5-Base** (baseline)  
   Model_path: ```google/flan-t5-base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

### Second Experiment: Model Performance with Discharge Summaries and LoRA Applied
**Example Notebook** Run all of the cells in the notebook ```second_experiment.ipynb``` (found in the ```./notebooks/``` directory) to run the models and reproduce our reported results.

This experiment contain four experiments:
1. Using **Clinical-T5-Base**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

2. Using **Clinical-T5-Sci**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Sci```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

3. Using **Clinical-T5-Scratch**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Scratch```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

4. Using **Google Flan-T5-Base** (baseline)  
   Model_path: ```google/flan-t5-base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

### Third Experiment. Model Performance with Discharge Summaries and BiLSTM Sequence Enhancer
**Example Notebook** Run all of the cells in the notebook ```third_experiment.ipynb``` (found in the ```./notebooks/``` directory) to run the models and reproduce our reported results.

This experiment contain four experiments:
1. Using **Clinical-T5-Base**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

2. Using **Clinical-T5-Sci**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Sci```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

3. Using **Clinical-T5-Scratch**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Scratch```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

4. Using **Google Flan-T5-Base** (baseline)  
   Model_path: ```google/flan-t5-base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

### Fourth Experiment: Model Performance with Early Clinical Notes (3 Days)
**Example Notebook** Run all of the cells in the notebook ```fourth_experiment.ipynb``` (found in the ```./notebooks/``` directory) to run the models and reproduce our reported results.

This experiment contain four experiments:
1. Using **Clinical-T5-Base**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/test.csv```

2. Using **Clinical-T5-Sci**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Sci```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/test.csv```

3. Using **Clinical-T5-Scratch**  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Scratch```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/test.csv```

4. Using **Google Flan-T5-Base** (baseline)  
   Model_path: ```google/flan-t5-base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/test.csv```

### Fifth Experiment: Clinical-T5-Base Performance with Augmented Data
**Example Notebook** Run all of the cells in the notebook ```fifth_experiment.ipynb``` (found in the ```./notebooks/``` directory) to run the models and reproduce our reported results.

This experiment contain six experiments:
1. Using **Clinical-T5-Base** for readmission prediction with augmented discharge summary notes. 
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/aug_discharge/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/discharge/test.csv```

2. Using **Clinical-T5-Base** for readmission prediction with augmented early (<3 days) clinical notes.  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/aug_early/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/test.csv```

3. Using **Clinical-T5-Base** for readmission prediction with early (<2 days) clinical notes.  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/2days/test.csv```

4. Using **Clinical-T5-Base** for readmission prediction with early (<3 days) clinical notes.  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/3days/test.csv```

5. Using **Clinical-T5-Base** for readmission prediction with early (<5 days) clinical notes.  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/5days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/5days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/5days/test.csv```

6. Using **Clinical-T5-Base** for readmission prediction with early (<7 days) clinical notes.  
   Model_path: ```/kaggle/input/clinicalt5/Clinical-T5-LLM/Clinical-T5-Base```
   data_path_discharge_train: ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/7days/train.csv```
   data_path_discharge_val  : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/7days/val.csv```
   data_path_discharge_test : ```/kaggle/input/clininicalnotes/Clinical-notes-preprocessed/7days/test.csv```


## Table of results:

### Table 2. The data split distribution across all admissions

| Split | Class | 3 Days | 3 Day Aug | 5 Days | 7 Days | Discharge | Discharge Aug |
|:-----:|:-----:|:------:|:---------:|:------:|:------:|:---------:|:-------------:|
| Train |   1   | 23901  | 47802     | 35020  | 43392  | 13134     | 26268         |
|       |   0   | 23892  | 47784     | 34103  | 41443  | 13111     | 26222         |
| Val   |   1   |  2986  |  2986     |  4545  |  5536  |  1613     |  1613         |
|       |   0   |  2788  |  2788     |  4029  |  4758  |  1424     |  1424         |
| Test  |   1   |  2904  |  2904     |  3777  |  3660  |  1697     |  1697         |
|       |   0   |  2537  |  2537     |  3093  |  2877  |  1366     |  1366         |

## First Experiment: Model Performance with Discharge Summaries
This table shows the performance of different models in predicting 30-day readmission using discharge summaries.  
Clinical-T5-Base, Clinical-T5-Sci, and Clinical-T5-Scratch demonstrate higher performance compared to the baseline (Google Flan-T5-Base).

---

### Table 4. Discharge summaries help Clinical-T5 predict 30-day readmission. 

| Proposed Model        | F1 Score | Confusion Matrix (TN / FP / FN / TP) | A.R   | A.P   | RP@80  | Accuracy |
|------------------------|----------|--------------------------------------|-------|-------|--------|----------|
| Clinical-T5-Base       | 0.6600   | 862 / 504 / 613 / 1084               | 0.6918 | 0.7152 | 0.1402 | 0.64     |
| Clinical-T5-Sci        | 0.6929   | 750 / 616 / 471 / 1226               | 0.6903 | 0.7088 | 0.1255 | 0.65     |
| Clinical-T5-Scratch    | 0.6554   | 909 / 457 / 647 / 1050               | 0.7025 | 0.7287 | 0.2080 | 0.64     |
| Google Flan-T5-Base    | 0.6491   | 813 / 553 / 616 / 1081               | 0.6716 | 0.6945 | 0.0548 | 0.62     |
| *(Baseline)*           |          |                                      |       |       |        |          |

---

### Explanation of Columns
- **Proposed Model**: The model used for prediction.  
- **F1 Score**: Harmonic mean of precision and recall.  
- **Confusion Matrix (TN / FP / FN / TP)**: Counts of true negatives, false positives, false negatives, and true positives.  
- **A.R**: AUC under ROC.  
- **A.P**: AUC under PRC.  
- **RP@80**: Recall at 80% precision.  
- **Accuracy**: Overall proportion of correct predictions.  

---

### Notes
- All metrics are reported using discharge summaries as input.
- Clinical-T5 variants outperform the baseline Google Flan-T5-Base.  

## Second Experiment: Model Performance with Discharge Summaries and LoRA Applied

This table shows the performance of different models when Low-Rank Adaptation (LoRA) is applied.  
RP@80 improves for Clinical-T5-Base, Clinical-T5-Scratch, and Clinical-T5-Sci, but drops for Google Flan-T5-Base.

---

### Table 6. Applying LoRA to Clinical-T5 and Google Flan-T5 using Discharge Summaries.

| Proposed Model        | F1 Score | Confusion Matrix (TN / FP / FN / TP) | A.R   | A.P   | RP@80  | Accuracy |
|------------------------|----------|--------------------------------------|-------|-------|--------|----------|
| Clinical-T5-Base       | 0.6678   | 803 / 563 / 564 / 1133               | 0.6870 | 0.7114 | 0.1992 | 0.63     |
| Clinical-T5-Sci        | 0.6602   | 837 / 529 / 600 / 1097               | 0.6822 | 0.7022 | 0.1273 | 0.63     |
| Clinical-T5-Scratch    | 0.6771   | 869 / 497 / 574 / 1123               | 0.7009 | 0.7232 | 0.1603 | 0.65     |
| Google Flan-T5-Base    | 0.6191   | 875 / 491 / 716 / 981                | 0.6572 | 0.6786 | 0.0354 | 0.61     |
| *(Baseline)*           |          |                                      |       |       |        |          |

---

### Notes
- LoRA improves recall at 80% precision (RP@80) for Clinical-T5 variants.  
- RP@80 decreases for the Google Flan-T5-Base baseline model.  

## Third Experiment. Model Performance with Discharge Summaries and BiLSTM Sequence Enhancer

This table shows the performance of different models when a one-layer BiLSTM is added as a sequence enhancer on top of the T5 encoder before pooling.

---

### Table 7. Adding a one-layer BiLSTM as a sequence enhancer on top of the T5 encoder before pooling.

| Proposed Model        | F1 Score | Confusion Matrix (TN / FP / FN / TP) | A.R   | A.P   | RP@80  | Accuracy |
|------------------------|----------|--------------------------------------|-------|-------|--------|----------|
| Clinical-T5-Base       | 0.6634   | 855 / 511 / 601 / 1096               | 0.6909 | 0.7216 | 0.2051 | 0.64     |
| Clinical-T5-Sci        | 0.6976   | 746 / 620 / 456 / 1241               | 0.6939 | 0.7147 | 0.1797 | 0.65     |
| Clinical-T5-Scratch    | 0.6602   | 869 / 497 / 616 / 1081               | 0.6958 | 0.7184 | 0.1886 | 0.64     |
| Google Flan-T5-Base    | 0.6125   | 927 / 439 / 754 / 943                | 0.6817 | 0.7026 | 0.1120 | 0.61     |
| *(Baseline)*           |          |                                      |       |       |        |          |

---

### Notes
- The addition of a BiLSTM sequence enhancer affects performance differently across models.  
- Clinical-T5-Sci shows the highest F1 score among the tested models.
- Clinical-T5-Base exhibiting the maximum RP80 of 0.2051.

## Fourth Experiment: Model Performance with Early Clinical Notes (3 Days)

This table shows the performance of different models in predicting 30-day readmission using only early clinical notes (3 days) modeled with Clinical-T5-Base and comparisons with other variants.

---

### Table 9. 30-day readmission using early clinical notes [3 days] modeled with Clinical-T5-Base

| Proposed Model        | F1 Score | Confusion Matrix (TN / FP / FN / TP) | A.R   | A.P   | RP@80  | Accuracy |
|------------------------|----------|--------------------------------------|-------|-------|--------|----------|
| Clinical-T5-Base       | 0.6333   | 1364 / 1173 / 818 / 1719             | 0.6520 | 0.6453 | 0.0879 | 0.61     |
| Clinical-T5-Sci        | 0.6337   | 1562 / 975 / 1105 / 1799             | 0.6658 | 0.6908 | 0.1040 | 0.62     |
| Clinical-T5-Scratch    | 0.6053   | 1713 / 824 / 1286 / 1618             | 0.6658 | 0.6777 | 0.0596 | 0.61     |
| Google Flan-T5-Base    | 0.6519   | 1214 / 1323 / 860 / 2044             | 0.6360 | 0.6596 | 0.0596 | 0.60     |
| *(Baseline)*           |          |                                      |       |       |        |          |

---

### Notes
- This evaluation focuses only on **early clinical notes (first 3 days)** as input.  
- Clinical-T5-Sci achieves the highest recall and precision balance in this setting.  

## Fifth Experiment: Clinical-T5-Base Performance with Augmented Data (Results obtained from our ablations)

This table shows the performance of Clinical-T5-Base on 30-day readmission prediction when trained and evaluated with different types of augmented and early clinical notes.

---

### Table 11. Clinical-T5-Base performance on 30-day readmission prediction with augmented data.

| Clinical Notes         | F1 Score | Confusion Matrix (TN / FP / FN / TP) | A.R   | A.P   | RP@80  | Accuracy |
|-------------------------|----------|--------------------------------------|-------|-------|--------|----------|
| Discharge (Aug.)        | 0.6233   | 415 / 951 / 498 / 1199               | 0.5005 | 0.5590 | 0.0077 | 0.53     |
| Early 3 days (Aug.)     | 0.6955   | 1095 / 1442 / 587 / 2312             | 0.6940 | 0.6923 | 0.1167 | 0.63     |
| Early (≤2 days)         | 0.6459   | 1140 / 717 / 807 / 1390              | 0.6754 | 0.7040 | 0.1707 | 0.62     |
| Early (≤3 days)         | 0.6254   | 1509 / 1028 / 1115 / 1789            | 0.6468 | 0.6731 | 0.0857 | 0.61     |
| Early (≤5 days)         | 0.6440   | 1736 / 1357 / 1339 / 2438            | 0.6472 | 0.6793 | 0.0892 | 0.61     |
| Early (≤7 days)         | 0.6492   | 1483 / 1394 / 1231 / 2429            | 0.6112 | 0.6391 | 0.0213 | 0.60     |

---

### Notes
- Results compare Clinical-T5-Base performance across **discharge notes, augmented early notes, and different early-day cutoffs**.  
- Early 3-day augmented notes show the highest F1 score in this table.  

## Citation
Please cite : (This will be updated after publication)
