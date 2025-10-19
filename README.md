# Facial Attractiveness Estimation

This project implements a deep learning model using TensorFlow and Keras to estimate facial attractiveness from images, as part of the CS559 homework. The model is a Convolutional Neural Network (CNN) designed for regression. Hyperparameter tuning is performed using the Optuna library.

## Authors

- BilkentID_1
- BilkentID_2

## File Structure

- `data_loader.py`: Contains functions to load the SCUT-FBP5500 dataset. It creates `tf.data.Dataset` pipelines for efficient training, validation, and testing. Labels are parsed directly from the image filenames.
- `model.py`: Defines the `create_model` function, which dynamically builds the CNN architecture based on a set of hyperparameters. This allows for exploration of different configurations (e.g., number of layers, dropout, batch normalization).
- `train.py`: The main script for training the model. It uses Optuna to run a hyperparameter search, finds the best combination of parameters based on validation Mean Absolute Error (MAE), and then trains a final model with these parameters, saving it to `best_attractiveness_model.h5`.
- `evaluate.py`: This script loads the saved model and evaluates its performance on the test set. It reports the final test MAE and generates images (`success_examples.png`, `failure_examples.png`) showing the model's best and worst predictions.
- `requirements.txt`: A list of necessary Python packages to run the project.

## How to Run

1.  **Set up the environment:**
    Install the required packages using pip.
    ```bash
    pip install -r requirements.txt
    ```

2.  **Download and Prepare the Dataset:**
    Ensure the `SCUT_FBP5500_downsampled` directory is in the root of the project, containing the `training`, `validation`, and `test` subdirectories.

3.  **Train the model:**
    Run the training script. This will start the Optuna hyperparameter search. The process may take a significant amount of time depending on your hardware and the number of trials (`N_TRIALS` in the script).
    ```bash
    python train.py
    ```
    After the search is complete, it will train the best model and save it as `best_attractiveness_model.h5`.

4.  **Evaluate the model:**
    Once the model is trained and saved, run the evaluation script to see its performance on the test set and generate example prediction images.
    ```bash
    python evaluate.py
    ```
