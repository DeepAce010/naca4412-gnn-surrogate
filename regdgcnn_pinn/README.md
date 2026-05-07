# RegDGCNN-based PINN for AirfRANS Airfoil Dataset

This project implements a Physics-Informed Neural Network (PINN) using a Regularized Dynamic Graph Convolutional Neural Network (RegDGCNN) backbone. It is designed to predict velocity fields (Ux, Uy) and pressure (P) around airfoils, trained on the AirfRANS dataset with a hybrid loss function combining data-driven MSE and Navier-Stokes residuals.

## Features
- **Backbone**: RegDGCNN adapted for coordinate-based inputs and PINN residuals.
- **Physics**: Incompressible Navier-Stokes equations (continuity and momentum).
- **Boundary Conditions**: Hard no-slip BC via Signed Distance Function (SDF) and soft far-field BCs.
- **Dataset**: AirfRANS dataset integration.
