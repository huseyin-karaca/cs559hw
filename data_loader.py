import tensorflow as tf
import pathlib

def parse_image_function(filename):
    """
    Parses a filename to extract the label, then reads and preprocesses the image.
    """
    # First, extract the filename from the full path.
    filename_only = tf.strings.regex_replace(filename, ".*[\\\\/]", "")
    
    # Then, split the filename to get the label.
    parts = tf.strings.split(filename_only, '_')
    label_str = parts[0]
    label = tf.strings.to_number(label_str, out_type=tf.float32)

    # Read and decode the image
    image_string = tf.io.read_file(filename)
    image_decoded = tf.image.decode_jpeg(image_string, channels=3)
    image = tf.image.convert_image_dtype(image_decoded, tf.float32)
    
    # Resize if necessary (though they are 80x80 already)
    image = tf.image.resize(image, [80, 80])
    
    return image, label

def create_dataset(data_dir, batch_size, shuffle=False, preprocessing_function=None):
    """
    Creates a tf.data.Dataset for training, validation, or testing.
    """
    data_dir = pathlib.Path(data_dir)
    
    # List all jpg files. We don't shuffle here, as dataset.shuffle() is more flexible.
    list_ds = tf.data.Dataset.list_files(str(data_dir/'*.jpg'), shuffle=False)
    
    # For training, we want to shuffle the file paths each epoch.
    if shuffle:
        # For perfect shuffling, the buffer size should be equal to or larger than the dataset size.
        # We list the files once with pathlib to get the count for an optimal buffer size.
        file_count = len(list(data_dir.glob('*.jpg')))
        list_ds = list_ds.shuffle(buffer_size=file_count, reshuffle_each_iteration=True)

    # Map the parsing function
    dataset = list_ds.map(parse_image_function, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Apply model-specific preprocessing if provided
    if preprocessing_function:
        dataset = dataset.map(lambda x, y: (preprocessing_function(x), y), num_parallel_calls=tf.data.AUTOTUNE)

    # Configure for performance
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset
