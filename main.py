


import tensorflow as tf
import wandb
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint  # ⬅ NEW
from data_loader import create_dataset
from model import create_model, PRE_TRAINED_MODELS
import optuna

# --- Constants ---
TRAIN_DIR = 'SCUT_FBP5500_downsampled/training'
VALID_DIR = 'SCUT_FBP5500_downsampled/validation'
TEST_DIR = 'SCUT_FBP5500_downsampled/test'

class PeriodicValidation(tf.keras.callbacks.Callback):
    def __init__(self, val_data, period=2, log_to_wandb=True):
        super().__init__()
        self.val_data = val_data
        self.period = period
        self.log_to_wandb = log_to_wandb

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.period == 0:
            val_loss, val_mae = self.model.evaluate(self.val_data, verbose=0)
            print(f"\n[PeriodicValidation] Epoch {epoch+1}: "
                  f"val_loss={val_loss:.4f}, val_mae={val_mae:.4f}")
            if self.log_to_wandb:
                wandb.log({
                    'periodic/val_loss': val_loss,
                    'periodic/val_mae': val_mae,
                    'epoch': epoch + 1
                })


def train_and_evaluate(params):
    """
    A simple and direct training loop that takes all tunable parameters.
    """
    print("--- Starting training with the following parameters: ---")
    for key, value in params.items():
        print(f"  {key}: {value}")
    print("---------------------------------------------------------")

        # --- Init WandB run ---
    wandb.init(
        project="facial-attractiveness-trainings_architectural_v3",
        config=params,
        name=params['model_architecture'] + "_" + params["loss_function"] +  "_" + str(params["learning_rate"]) + "_" + str(params["batch_size"]) + "_run",
        tags=["regression", "cs559", "transfer" if params['model_architecture'] != 'Custom_CNN' else "custom"],
        reinit=True
    )

    # 1. Get the correct preprocessing function for the chosen model
    preprocessing_function = None
    if params['model_architecture'] in PRE_TRAINED_MODELS:
        _, preprocessing_function = PRE_TRAINED_MODELS[params['model_architecture']]

    # 2. Create the datasets
    train_dataset = create_dataset(
        TRAIN_DIR, 
        params['batch_size'], 
        shuffle=True, 
        preprocessing_function=preprocessing_function
    )
    valid_dataset = create_dataset(
        VALID_DIR, 
        params['batch_size'], 
        preprocessing_function=preprocessing_function
    )
    test_dataset = create_dataset(
        TEST_DIR, 
        params['batch_size'], 
        preprocessing_function=preprocessing_function
    )

    # 3. Create the model
    # The create_model function will build the correct architecture based on the params.
    model = create_model(params)
    model.summary(print_fn=wandb.termwarn)  # Logs model summary to WandB

    # 4. Set up callbacks
    # Early stopping is used to prevent overfitting, as mentioned in the homework.
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_mae', 
        patience=params['early_stopping_patience'], 
        restore_best_weights=True
    )
    callbacks = [
        early_stopping,
        WandbMetricsLogger(log_freq="epoch"), 
        PeriodicValidation(valid_dataset, period=2)  # ← evaluate every 2 epochs
    ]

    # 5. Train the model
    print("\n--- Starting Model Training ---")
    model.fit(
        train_dataset,
        epochs=params['epochs'],
        validation_data=valid_dataset,
        callbacks=callbacks
    )

    # 6. Evaluate the final model on the test set
    print("\n--- Evaluating Model on Test Set ---")
    test_loss, test_mae = model.evaluate(test_dataset)
    print(f"Final Test MAE: {test_mae:.4f}")
    print(f"Final Test Loss: {test_loss:.4f}")
    
    wandb.log({'test_loss': test_loss, 'test_mae': test_mae})
    wandb.finish()

    return test_mae

if __name__ == '__main__':
    # =========================================================================
    # ALL TUNABLE PARAMETERS ARE DEFINED HERE
    # You can change any of these values to run your experiments.
    # =========================================================================
    
    # --- Example Configuration for a Custom CNN ---

    # --- To run a transfer learning model, you could use a config like this: ---
    # experiment_params = {
    #     'model_architecture': 'VGG16',
    #     'num_dense_layers': 1,
    #     'dense_units_0': 256,
    #     'loss_function': 'mean_absolute_error',
    #     'dropout_rate': 0.5,
    #     'learning_rate': 1e-4,
    #     'batch_size': 32,
    #     'epochs': 50,
    #     'early_stopping_patience': 5,
    # }

    # Run the training and evaluation
    wandb.login(key="9e654cc53b1fa3a0e31232d46a0c80f542c517f8")  # Make sure your API key is set (either here or via environment)

    def objective(trial):

        model_arch = trial.suggest_categorical('model_architecture', ['Custom_CNN']) #'VGG16', 'ResNet50', 'MobileNetV2'])
        params = {
            'model_architecture': model_arch,
            'learning_rate': trial.suggest_categorical('learning_rate', [1e-4]),
            'batch_size': trial.suggest_categorical('batch_size', [16]),#, 32, 64]),
            'loss_function': trial.suggest_categorical('loss_function', ['mean_absolute_error']), #, 'mean_squared_error',"huber"]),
            'num_dense_layers': 1, #trial.suggest_int('num_dense_layers', 1, 3),
            'dropout_rate': 0.3, #trial.suggest_float('dropout_rate', 0.0, 0.6),
            'epochs': 50,  # Keep fixed for consistency
            'early_stopping_patience': 8,  # Keep fixed for consistency
        }

        # Add architecture-specific parameters for Custom CNN
        if model_arch == 'Custom_CNN':
            params['initializer'] = trial.suggest_categorical('initializer', ['glorot_uniform'])#, 'random_normal'])
            params['use_batch_norm'] = trial.suggest_categorical('use_batch_norm', [True])#, False])
            params['l2_reg'] = 1e-6 #trial.suggest_float('l2_reg', 1e-6), 1e-2, log=True)
            params['num_conv_layers'] = 3 # trial.suggest_int('num_conv_layers', 2, 4)
            for i in range(params['num_conv_layers']):
                params[f'filters_{i}'] = trial.suggest_categorical(f'filters_{i}', [32, 64, 128])
        
        # All models have a dense head - add dense layer parameters
        for i in range(params['num_dense_layers']):
            params[f'dense_units_{i}'] = 64 #trial.suggest_categorical(f'dense_units_{i}', [64, 128, 256, 512])


        return train_and_evaluate(params)

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=27)

























    
