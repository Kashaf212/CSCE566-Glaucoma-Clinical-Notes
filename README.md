# CSCE566-Glaucoma-Clinical-Notes
CSCE 566 Data Mining, Final Project (Problem 2), University of Louisiana at Lafayette

Author: Kashaf Jamil (C00630507)

This project trains deep learning models that read a clinical note and predict if the patient has glaucoma. It also checks how well each model works for Asian, Black and White patients.

###Data

The clinical notes come from the FairCLIP (Harvard FairVLMed) dataset. The file clinical_notes.csv has 10,000 notes, the glaucoma label, the demographic attributes, and a use column with the split (7,000 train, 1,000 validation, 2,000 test).

The data file is not included in this repository. Put clinical_notes.csv in the same folder as the notebook.

###Models

Baselines: LSTM, GRU, 1D CNN and Transformer.

Improved model: a bidirectional GRU with attention pooling, trained with and without race balanced loss weights.

Extra check: a GRU trained on the GPT-4 summaries instead of the raw notes.

###Metrics

Overall AUC, sensitivity, specificity, AUC for Asian, Black and White patients, and the equity scaled AUC (ES-AUC). The threshold for sensitivity and specificity is chosen on the validation set.

###Results

Test set, mean over 3 seeds.

Model	AUC	Sensitivity	Specificity	AUC Asian	AUC Black	AUC White	ES-AUC
LSTM	0.8281	0.8237	0.6967	0.9111	0.8488	0.8168	0.7427
GRU	0.8252	0.8557	0.6513	0.9130	0.8403	0.8133	0.7402
1D CNN	0.8755	0.8563	0.7202	0.9418	0.8964	0.8655	0.7981
Transformer	0.8560	0.8387	0.7073	0.9339	0.8760	0.8447	0.7717
BiGRU + attention	0.8716	0.8615	0.7001	0.9341	0.8936	0.8611	0.7959
BiGRU + attention + race weights	0.8636	0.8465	0.7052	0.9299	0.8952	0.8497	0.7768
GRU on GPT-4 summary	0.7773	0.7524	0.6667	0.7803	0.7857	0.7790	0.7632
###How to run

The code uses TensorFlow / Keras.

conda create -n tf tensorflow
conda activate tf
pip install pandas scikit-learn matplotlib notebook
jupyter notebook glaucoma_notes.ipynb

Then run all cells. With a GPU the notebook trains each model with 3 seeds, on a CPU with 1 seed. The results in this README were made on a GPU in Google Colab.

The notebook saves results_all_seeds.csv, results_mean.csv, roc_curves.png and group_auc.png.

###Files

glaucoma_notes.ipynb is the full code: data loading, preprocessing, models, training, evaluation and plots.
