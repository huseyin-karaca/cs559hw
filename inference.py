
import os
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Tuple, List


def load_test_data(data_dir: str, image_size: Tuple[int, int] = (80, 80)):
    test_dir = os.path.join(data_dir, "test")
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    image_extensions = ['.jpg', '.jpeg']
    test_files = []
    for ext in image_extensions:
        test_files.extend(list(Path(test_dir).glob(f"*{ext}")))
        test_files.extend(list(Path(test_dir).glob(f"*{ext.upper()}")))
    if len(test_files) == 0:
        raise ValueError(f"No images found in {test_dir}")
    file_paths = []
    labels = []
    for file_path in test_files:
        filename = file_path.name
        try:
            rating = float(filename.split('_')[0])
            file_paths.append(str(file_path))
            labels.append(rating)
        except (ValueError, IndexError):
            print(f"Warning: Could not extract rating from filename: {filename}")
            continue
    if len(file_paths) == 0:
        raise ValueError("No valid test images found with proper naming format (rating_filename.jpg)")

    print(f"Successfully loaded {len(file_paths)} test samples")
    
    def decode_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, image_size)
        img = img / 255.0 
        return img, label
        
    paths_ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    test_ds = paths_ds.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    test_ds = test_ds.batch(32)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    return test_ds, len(file_paths)

def rounded_mae(y_true: tf.Tensor, y_pred: tf.Tensor) -> float:
    y_pred_rounded = tf.round(y_pred * 2.0) / 2.0  # Round to nearest 0.5
    mae = tf.reduce_mean(tf.abs(y_true - y_pred_rounded))
    return float(mae.numpy())

def evaluate_model(model_path: str, data_dir: str, image_size: Tuple[int, int] = (80, 80)):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as e:
        print(f"Error loading model: {e}")
        raise
    print(f"\nLoading test data from: {data_dir}")
    test_ds, num_samples = load_test_data(data_dir, image_size)
    print(f"Test data loaded: {num_samples} samples")
    print(f"\nRunning inference on test set...")
    all_predictions = []
    all_labels = []
    for batch_images, batch_labels in test_ds:
        predictions = model.predict(batch_images, verbose=0)
        all_predictions.extend(predictions.flatten())
        all_labels.extend(batch_labels.numpy())
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    print(f"\nResults:")
    print("=" * 70)
    mae = np.mean(np.abs(all_labels - all_predictions))
    print(f"   MAE (Standard):        {mae:.6f}")
    predictions_rounded = np.round(all_predictions * 2.0) / 2.0
    mae_rounded = np.mean(np.abs(all_labels - predictions_rounded))
    print(f"   MAE (Rounded):         {mae_rounded:.6f}  ← Main Metric")
    mse = np.mean((all_labels - all_predictions) ** 2)
    rmse = np.sqrt(mse)
    for i in range(min(10, len(all_labels))):
        true_val = all_labels[i]
        pred_val = all_predictions[i]
        rounded_val = predictions_rounded[i]
        error = abs(true_val - rounded_val)
        print(f"   {true_val:<8.2f} {pred_val:<12.4f} {rounded_val:<10.2f} {error:<10.4f}")
    print(f"   Final Test MAE (Rounded): {mae_rounded:.6f}")
    return mae_rounded

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--model',
        type=str,
        default='final_model.h5',
    )
    parser.add_argument(
        '--data',
        type=str,
        default='./data',
    )
    parser.add_argument(
        '--image_size',
        type=int,
        nargs=2,
        default=[80, 80],
    )
    args = parser.parse_args()
    try:
        mae_rounded = evaluate_model(
            model_path=args.model,
            data_dir=args.data,
            image_size=tuple(args.image_size)
        )
        return 0
    except Exception as e:
        print(f"\nError during inference: {e}")
        import traceback
        traceback.print_exc()
        return 1
if __name__ == "__main__":
    exit(main())
