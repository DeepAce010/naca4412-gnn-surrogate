\# Graph-Based Deep Learning Surrogate Modeling for Airfoil Cp Prediction



Surrogate model for predicting near-field volumetric pressure coefficient (Cp) 

distribution around a NACA 4412 airfoil using a Regularized Dynamic Graph 

Convolutional Neural Network (RegDGCNN).



\## Project Structure

\- src/dataset.py   — Data loading and normalization

\- src/model.py     — RegDGCNN architecture

\- src/train.py     — Training pipeline

\- src/evaluate.py  — Evaluation metrics

\- src/visualize.py — Contour plot visualization



\## Results

\- Validation R² = 0.9989

\- MAE = 0.015

\- Outperforms MLP baseline (R² = 0.895)



\## Requirements

See requirements.txt



\## Data

CFD data generated using ANSYS Fluent 2025R1.

21 AoA cases, NACA 4412, C-domain, velocity decomposition method.

Data not included in repo due to size — contact authors.



\## Authors

Dipesh Paudel, Nisha Khanal, Prashant Sharma, Bipsan Nepal, Sachin Saud

IOE Pulchowk Campus / Accelerated Komputing Pvt. Ltd.

