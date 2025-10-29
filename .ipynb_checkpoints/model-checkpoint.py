import tensorflow as tf

# A dictionary mapping model names to their base model class and preprocessing function
PRE_TRAINED_MODELS = {
    'VGG16': (tf.keras.applications.VGG16, tf.keras.applications.vgg16.preprocess_input),
    'ResNet50': (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input),
    'MobileNetV2': (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
    'EfficientNetB0': (tf.keras.applications.EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input),
}

def create_custom_cnn(params):
    """
    Creates a custom CNN model based on the given hyperparameters.
    """
    model = tf.keras.models.Sequential(name="Custom_CNN")
    
    # Input layer
    model.add(tf.keras.layers.Input(shape=(80, 80, 3)))
    
    # Convolutional layers
    for i in range(params['num_conv_layers']):
        model.add(tf.keras.layers.Conv2D(
            filters=params[f'filters_{i}'],
            kernel_size=(3, 3),
            activation='relu',
            kernel_initializer=params['initializer'],
            kernel_regularizer=tf.keras.regularizers.l2(params.get('l2_reg', 0)) if params.get('l2_reg', 0) > 0 else None
        ))
        if params['use_batch_norm']:
            model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    # Flatten layer
    model.add(tf.keras.layers.Flatten())
    
    # Dense layers
    for i in range(params['num_dense_layers']):
        model.add(tf.keras.layers.Dense(
            units=params[f'dense_units_{i}'],
            activation='relu',
            kernel_initializer=params['initializer'],
            kernel_regularizer=tf.keras.regularizers.l2(params.get('l2_reg', 0)) if params.get('l2_reg', 0) > 0 else None
        ))
        if params['use_batch_norm']:
            model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(params['dropout_rate']))

    # Output layer (regression)
    model.add(tf.keras.layers.Dense(1, activation='linear'))
    
    return model

def create_transfer_model(params):
    """
    Creates a transfer learning model using a pre-trained base.
    """
    base_model_name = params['model_architecture']
    BaseClass, _ = PRE_TRAINED_MODELS[base_model_name]

    # Load base model
    base_model = BaseClass(weights='imagenet', include_top=False, input_shape=(80, 80, 3))
    base_model.trainable = False

    # Create new head
    inputs = tf.keras.Input(shape=(80, 80, 3))
    # Note: Preprocessing is handled in the data_loader now, not in the model graph.
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    for i in range(params['num_dense_layers']):
        x = tf.keras.layers.Dense(params[f'dense_units_{i}'], activation='relu')(x)
    
    x = tf.keras.layers.Dropout(params['dropout_rate'])(x)
    output = tf.keras.layers.Dense(1, activation='linear')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=output, name=base_model_name)
    return model

def create_model(params):
    """
    A factory function that creates either a custom or transfer learning model.
    """
    model_type = params['model_architecture']
    
    if model_type == 'Custom_CNN':
        model = create_custom_cnn(params)
    elif model_type in PRE_TRAINED_MODELS:
        model = create_transfer_model(params)
    else:
        raise ValueError(f"Unknown model architecture: {model_type}")

    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=params['learning_rate']),
        loss=params['loss_function'],
        metrics=['mae']
    )
    
    return model

