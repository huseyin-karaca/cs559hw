import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pathlib
import argparse
import mlflow

from data_loader import create_dataset, parse_image_function

# --- Constants ---
TEST_DIR = 'SCUT_FBP5500_downsampled/test'
BATCH_SIZE = 32

def generate_plots(model, test_dir):
    """Generates and saves success and failure example plots."""
    print("\nGenerating success and failure examples...")
    
    test_image_paths = sorted(list(pathlib.Path(test_dir).glob('*.jpg')))
    
    images = []
    labels = []
    for path in test_image_paths:
        img, lbl = parse_image_function(str(path))
        images.append(img.numpy())
        labels.append(lbl.numpy())

    images = np.array(images)
    labels = np.array(labels)

    predictions = model.predict(images).flatten()
    errors = np.abs(labels - predictions)
    
    sorted_indices = np.argsort(errors)
    
    num_examples = 5
    success_indices = sorted_indices[:num_examples]
    failure_indices = sorted_indices[-num_examples:][::-1]

    # Plot Successes
    plt.figure(figsize=(15, 5))
    plt.suptitle("Success Examples (Lowest MAE)", fontsize=16)
    for i, idx in enumerate(success_indices):
        plt.subplot(1, num_examples, i + 1)
        plt.imshow(images[idx])
        plt.title(f"True: {labels[idx]:.2f}\nPred: {predictions[idx]:.2f}")
        plt.axis('off')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    success_plot_path = "success_examples.png"
    plt.savefig(success_plot_path)
    print(f"Saved success examples to {success_plot_path}")

    # Plot Failures
    plt.figure(figsize=(15, 5))
    plt.suptitle("Failure Examples (Highest MAE)", fontsize=16)
    for i, idx in enumerate(failure_indices):
        plt.subplot(1, num_examples, i + 1)
        plt.imshow(images[idx])
        plt.title(f"True: {labels[idx]:.2f}\nPred: {predictions[idx]:.2f}")
        plt.axis('off')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    failure_plot_path = "failure_examples.png"
    plt.savefig(failure_plot_path)
    print(f"Saved failure examples to {failure_plot_path}")
    
    return success_plot_path, failure_plot_path

def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained model from an MLflow run.")
    parser.add_argument("--run_id", type=str, required=True, help="MLflow run ID to load the model from.")
    args = parser.parse_args()

    # --- Load Model ---
    print(f"Loading model from MLflow run ID: {args.run_id}...")
    try:
        model_uri = f"runs:/{args.run_id}/model"
        model = mlflow.tensorflow.load_model(model_uri)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # --- Load Test Data ---
    print(f"Loading test data from {TEST_DIR}...")
    test_dataset = create_dataset(TEST_DIR, BATCH_SIZE, shuffle=False)

    # --- Evaluate on Test Set ---
    print("Evaluating model on the test set...")
    results = model.evaluate(test_dataset)
    print(f"Test Loss: {results[0]:.4f}")
    print(f"Test MAE: {results[1]:.4f}")

    # --- Generate and Save Plots ---
    generate_plots(model, TEST_DIR)
    
if __name__ == "__main__":
    main()
