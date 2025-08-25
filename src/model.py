import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.optimizers import Adam

class HindiCharacterModel:
    """Class for creating models to classify Hindi alphabet characters"""
    
    def __init__(self, num_classes, input_shape=(128, 128, 3)):
        """
        Initialize the model builder
        
        Args:
            num_classes: Number of Hindi character classes to predict
            input_shape: Input image shape (height, width, channels)
        """
        self.num_classes = num_classes
        self.input_shape = input_shape
        
    def build_mobilenet_model(self, learning_rate=0.001, dropout_rate=0.5, fine_tune_layers=0):
        """
        Build a MobileNetV2-based transfer learning model
        
        Args:
            learning_rate: Learning rate for the optimizer
            dropout_rate: Dropout rate for regularization (0-1)
            fine_tune_layers: Number of top layers to unfreeze for fine-tuning (0 means all frozen)
            
        Returns:
            Compiled Keras model
        """
        # Load MobileNetV2 with pre-trained ImageNet weights
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # If fine-tuning is requested, unfreeze some top layers
        if fine_tune_layers > 0:
            # MobileNetV2 has 155 layers, so we calculate which layers to unfreeze
            # We'll unfreeze the specified number of layers from the end
            for layer in base_model.layers[-fine_tune_layers:]:
                layer.trainable = True
        
        # Build the top of the model for classification
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            BatchNormalization(),
            Dense(256, activation='relu'),
            Dropout(dropout_rate),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"Created MobileNetV2 model with {fine_tune_layers} fine-tuned layers")
        return model

    def build_efficientnet_model(self, learning_rate=0.001, dropout_rate=0.5, fine_tune_layers=0):
        """
        Build an EfficientNetB0-based transfer learning model
        
        Args:
            learning_rate: Learning rate for the optimizer
            dropout_rate: Dropout rate for regularization (0-1)
            fine_tune_layers: Number of top layers to unfreeze for fine-tuning
            
        Returns:
            Compiled Keras model
        """
        # Load EfficientNetB0 with pre-trained ImageNet weights
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # If fine-tuning is requested, unfreeze some top layers
        if fine_tune_layers > 0:
            for layer in base_model.layers[-fine_tune_layers:]:
                layer.trainable = True
        
        # Build the top of the model for classification
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            BatchNormalization(),
            Dense(512, activation='relu'),
            Dropout(dropout_rate),
            Dense(256, activation='relu'),
            Dropout(dropout_rate/2),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"Created EfficientNetB0 model with {fine_tune_layers} fine-tuned layers")
        return model
    
    def build_custom_cnn(self, learning_rate=0.001):
        """
        Build a custom CNN from scratch for Hindi character recognition
        
        Args:
            learning_rate: Learning rate for the optimizer
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=self.input_shape),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation='relu', padding='same'),
            MaxPooling2D(pool_size=(2, 2)),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu', padding='same'),
            MaxPooling2D(pool_size=(2, 2)),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu', padding='same'),
            MaxPooling2D(pool_size=(2, 2)),
            
            # Flatten and Dense Layers
            Flatten(),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("Created custom CNN model")
        return model


def get_model(model_type, num_classes, input_shape=(128, 128, 3), **kwargs):
    """
    Factory function to create a model based on specified type
    
    Args:
        model_type: Type of model ('mobilenet', 'efficientnet', or 'custom_cnn')
        num_classes: Number of Hindi character classes
        input_shape: Input image shape
        **kwargs: Additional arguments to pass to the model builder
        
    Returns:
        Compiled Keras model
    """
    model_builder = HindiCharacterModel(num_classes, input_shape)
    
    if model_type.lower() == 'mobilenet':
        return model_builder.build_mobilenet_model(**kwargs)
    elif model_type.lower() == 'efficientnet':
        return model_builder.build_efficientnet_model(**kwargs)
    elif model_type.lower() == 'custom_cnn':
        return model_builder.build_custom_cnn(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose from 'mobilenet', 'efficientnet', or 'custom_cnn'.")


# Example usage
if __name__ == "__main__":
    # This is just an example to show how to use the model builder
    # Assuming you have 49 Hindi characters to classify
    num_classes = 49  # Update this based on your actual dataset
    
    # Create a MobileNetV2 model (recommended)
    model = get_model(
        model_type='mobilenet',
        num_classes=num_classes,
        learning_rate=0.001,
        dropout_rate=0.5,
        fine_tune_layers=23  # Fine-tune top 23 layers
    )
    
    # Print model summary
    model.summary()
    
    # Alternative: Create an EfficientNetB0 model
    # model = get_model('efficientnet', num_classes)
    
    # Alternative: Create a custom CNN model
    # model = get_model('custom_cnn', num_classes)