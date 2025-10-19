import optuna
import tensorflow as tf
import mlflow
import mlflow.tensorflow

from data_loader import create_dataset
from model import create_model, PRE_TRAINED_MODELS
from evaluate import generate_plots

# --- Constants ---
TRAIN_DIR = 'SCUT_FBP5500_downsampled/training'
VALID_DIR = 'SCUT_FBP5500_downsampled/validation'
TEST_DIR = 'SCUT_FBP5500_downsampled/test'
EPOCHS = 50
PATIENCE = 5
N_TRIALS = 50 # Increased trials for a wider search space

def objective(trial):
    """
    Optuna objective function to train and evaluate a model.
    """
    with mlflow.start_run(nested=True):
        # --- Hyperparameter Search Space ---
        # 1. Choose model architecture
        model_arch = trial.suggest_categorical('model_architecture', ['Custom_CNN', 'VGG16', 'ResNet50', 'MobileNetV2', 'EfficientNetB0'])
        
        params = {
            'model_architecture': model_arch,
            'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
            'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
            'loss_function': trial.suggest_categorical('loss_function', ['mean_absolute_error', 'mean_squared_error']),
            'num_dense_layers': trial.suggest_int('num_dense_layers', 1, 3),
            'dropout_rate': trial.suggest_float('dropout_rate', 0.0, 0.6),
        }

        # 2. Add architecture-specific parameters
        if model_arch == 'Custom_CNN':
            params['initializer'] = trial.suggest_categorical('initializer', ['glorot_uniform', 'random_normal'])
            params['use_batch_norm'] = trial.suggest_categorical('use_batch_norm', [True, False])
            params['l2_reg'] = trial.suggest_float('l2_reg', 1e-6, 1e-2, log=True)
            params['num_conv_layers'] = trial.suggest_int('num_conv_layers', 2, 4)
            for i in range(params['num_conv_layers']):
                params[f'filters_{i}'] = trial.suggest_categorical(f'filters_{i}', [32, 64, 128])
        
        # All models have a dense head
        for i in range(params['num_dense_layers']):
            params[f'dense_units_{i}'] = trial.suggest_categorical(f'dense_units_{i}', [64, 128, 256, 512])

        mlflow.log_params(params)

        # 3. Get the correct preprocessing function
        preprocessing_function = None
        if model_arch in PRE_TRAINED_MODELS:
            _, preprocessing_function = PRE_TRAINED_MODELS[model_arch]

        # --- Data Loading ---
        train_dataset = create_dataset(TRAIN_DIR, params['batch_size'], shuffle=True, preprocessing_function=preprocessing_function)
        valid_dataset = create_dataset(VALID_DIR, params['batch_size'], preprocessing_function=preprocessing_function)

        # --- Model Creation ---
        model = create_model(params)

        # --- Training ---
        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_mae', patience=PATIENCE, restore_best_weights=True)
        mlflow.tensorflow.autolog(log_models=False, silent=True, registered_model_name=model.name)
        
        history = model.fit(
            train_dataset,
            epochs=EPOCHS,
            validation_data=valid_dataset,
            callbacks=[early_stopping],
            verbose=0
        )

        # Log and return the best validation MAE
        best_val_mae = min(history.history['val_mae'])
        mlflow.log_metric("best_val_mae", best_val_mae)
        return best_val_mae

def main():
    mlflow.set_experiment("Facial Attractiveness Estimation")
    
    with mlflow.start_run(run_name="Modular_Arch_Search") as parent_run:
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=N_TRIALS)

        mlflow.log_params(study.best_params)
        mlflow.log_metric("best_validation_mae", study.best_value)

        print("\n" + "="*50)
        print("OPTIMIZATION FINISHED")
        print(f"Number of finished trials: {len(study.trials)}")
        print("Best trial:")
        trial = study.best_trial
        print(f"  Value (Best MAE): {trial.value:.4f}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")
        print("="*50 + "\n")

        # --- Train and Save Best Model ---
        print("Training the best model with the optimal hyperparameters...")
        best_params = trial.params
        
        # Get preprocessing function for the best model
        preprocessing_function = None
        if best_params['model_architecture'] in PRE_TRAINED_MODELS:
            _, preprocessing_function = PRE_TRAINED_MODELS[best_params['model_architecture']]

        train_dataset = create_dataset(TRAIN_DIR, best_params['batch_size'], shuffle=True, preprocessing_function=preprocessing_function)
        valid_dataset = create_dataset(VALID_DIR, best_params['batch_size'], preprocessing_function=preprocessing_function)
        test_dataset = create_dataset(TEST_DIR, best_params['batch_size'], preprocessing_function=preprocessing_function)

        best_model = create_model(best_params)

        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_mae', patience=PATIENCE, restore_best_weights=True)
        
        # Log the final model and its full training history to MLflow
        mlflow.tensorflow.autolog(log_models=True, silent=True, registered_model_name=best_model.name)

        best_model.fit(
            train_dataset,
            epochs=EPOCHS,
            validation_data=valid_dataset,
            callbacks=[early_stopping],
            verbose=1
        )

        print("\nEvaluating final model on test set...")
        test_loss, test_mae = best_model.evaluate(test_dataset)
        mlflow.log_metric("final_test_loss", test_loss)
        mlflow.log_metric("final_test_mae", test_mae)

        # Generate and log plots
        success_plot, failure_plot = generate_plots(best_model, TEST_DIR)
        mlflow.log_artifact(success_plot, "evaluation_plots")
        mlflow.log_artifact(failure_plot, "evaluation_plots")

        print("\nBest model and evaluation artifacts logged to MLflow.")
        print(f"Find your experiment run at: {mlflow.get_artifact_uri()}")


if __name__ == "__main__":
    main()
