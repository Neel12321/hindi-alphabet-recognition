import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import re
from sklearn.model_selection import train_test_split

class DataLoader:
    def __init__(self, train_dir, val_dir=None, img_size=(128, 128), batch_size=32, validation_split=0.2):
        """
        Initialize the DataLoader with directories and parameters
        
        Args:
            train_dir: Path to training dataset directory
            val_dir: Path to validation dataset directory (can be None)
            img_size: Target size for images (height, width)
            batch_size: Number of samples per batch
            validation_split: Fraction of training data to use for validation when val_dir is None
        """
        self.train_dir = train_dir
        self.val_dir = val_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.use_train_val_split = val_dir is None or validation_split > 0
        
        # Get class names from training directory structure
        self.class_names = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
        self.num_classes = len(self.class_names)
        
        # Create a class index mapping
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.class_names)}
        
        # Collect all training file paths and prepare for train/val split if needed
        if self.use_train_val_split:
            self._prepare_train_val_split()
        
        print(f"Found {self.num_classes} classes: {self.class_names}")
    
    def _prepare_train_val_split(self):
        """Prepare training and validation splits from training directory"""
        self.train_files = []
        self.train_labels = []
        self.val_files = []
        self.val_labels = []
        
        # Collect all files and their class indices
        all_files = []
        all_labels = []
        
        for class_name in self.class_names:
            class_idx = self.class_to_idx[class_name]
            class_dir = os.path.join(self.train_dir, class_name)
            file_list = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                        if os.path.isfile(os.path.join(class_dir, f))]
            
            all_files.extend(file_list)
            all_labels.extend([class_idx] * len(file_list))
        
        # Split into training and validation
        if self.validation_split > 0:
            self.train_files, self.val_files, self.train_labels, self.val_labels = train_test_split(
                all_files, all_labels, test_size=self.validation_split, stratify=all_labels, random_state=42
            )
            print(f"Split {len(all_files)} images into {len(self.train_files)} training and {len(self.val_files)} validation")
    
    def _create_train_generator(self, augmentation=True):
        """Create and return a data generator for the training set with optional augmentation"""
        if augmentation:
            # Data augmentation for training
            train_datagen = ImageDataGenerator(
                rescale=1./255,
                rotation_range=10,
                width_shift_range=0.1,
                height_shift_range=0.1,
                shear_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
                fill_mode='nearest'
            )
        else:
            # No augmentation, just rescaling
            train_datagen = ImageDataGenerator(rescale=1./255)
        
        # Load images from directory structure
        train_generator = train_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=True
        )
        
        return train_generator
    
    def _process_validation_images(self):
        """
        Process validation images using labels.txt file
        Returns a tuple of (images, labels)
        """
        images = []
        labels = []
        
        # Path to labels file
        labels_file = os.path.join(self.val_dir, 'labels.txt')
        
        if not os.path.isfile(labels_file):
            print(f"Warning: labels.txt not found in {self.val_dir}. Falling back to filename pattern matching.")
            # For backward compatibility, define pattern if needed
            self.val_pattern = r'([a-zA-Z0-9]+)_.*\.(jpg|jpeg|png)'
            
            val_files = [f for f in os.listdir(self.val_dir) if os.path.isfile(os.path.join(self.val_dir, f))]
            
            for img_file in val_files:
                # Try to extract class from filename
                match = re.search(self.val_pattern, img_file)
                if match:
                    class_name = match.group(1)
                    if class_name in self.class_to_idx:
                        # Load and preprocess image
                        img_path = os.path.join(self.val_dir, img_file)
                        try:
                            img = Image.open(img_path).resize(self.img_size)
                            img_array = np.array(img) / 255.0  # Normalize to [0,1]
                            
                            # Convert grayscale to RGB if needed
                            if len(img_array.shape) == 2:
                                img_array = np.stack((img_array,) * 3, axis=-1)
                                
                            images.append(img_array)
                            
                            # One-hot encode the label
                            label = np.zeros(self.num_classes)
                            label[self.class_to_idx[class_name]] = 1
                            labels.append(label)
                        except Exception as e:
                            print(f"Error processing {img_file}: {e}")
            return np.array(images), np.array(labels)
        
        # Read labels file
        label_mapping = {}
        
        with open(labels_file, 'r', encoding='utf-8') as f:
            for line in f:
                # Assuming format: image_filename.jpg class_name
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_file = parts[0]
                    class_name = parts[1]  # Adjust index if format is different
                    if class_name in self.class_to_idx:
                        label_mapping[img_file] = class_name
                    else:
                        print(f"Warning: Unknown class '{class_name}' for image {img_file}")
        
        print(f"Loaded {len(label_mapping)} image-to-class mappings from labels.txt")
        
        # Process images using the mapping
        for img_file, class_name in label_mapping.items():
            img_path = os.path.join(self.val_dir, img_file)
            if os.path.isfile(img_path):
                try:
                    img = Image.open(img_path).resize(self.img_size)
                    img_array = np.array(img) / 255.0  # Normalize to [0,1]
                    
                    # Convert grayscale to RGB if needed
                    if len(img_array.shape) == 2:
                        img_array = np.stack((img_array,) * 3, axis=-1)
                    elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
                        # Handle RGBA images by removing alpha channel
                        img_array = img_array[:, :, :3]
                        
                    images.append(img_array)
                    
                    # One-hot encode the label
                    label = np.zeros(self.num_classes)
                    label[self.class_to_idx[class_name]] = 1
                    labels.append(label)
                except Exception as e:
                    print(f"Error processing {img_file}: {e}")
            else:
                print(f"Warning: Image file not found: {img_path}")
        
        print(f"Processed {len(images)} validation images from labels.txt")
        return np.array(images), np.array(labels)
    
    def _create_val_generator_from_array(self):
        """Create a validation generator from processed arrays"""
        val_images, val_labels = self._process_validation_images()
        
        val_dataset = tf.data.Dataset.from_tensor_slices((val_images, val_labels))
        val_dataset = val_dataset.batch(self.batch_size)
        
        return val_dataset
    
    def _create_val_generator_alternative(self):
        """
        Alternative method if validation images cannot be processed by pattern matching
        This approach uses ImageDataGenerator but requires manual labeling or modification
        """
        # Just rescaling for validation, no augmentation
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        # You would need to prepare validation data in a format that works with flow_from_directory
        # or create a custom method to extract labels from filenames
        
        # This is a placeholder that would need to be customized based on your validation data structure
        print("Warning: Validation generator needs customization based on your data structure")
        return None
    
    # Add this new method to create a dataset from file paths
    def _create_dataset_from_paths(self, file_paths, labels, is_training=False):
        """Create a TF dataset from file paths and labels"""
        def _process_path(file_path, label):
            # Load the image
            img = tf.io.read_file(file_path)
            img = tf.image.decode_image(img, channels=3, expand_animations=False)
            img = tf.image.resize(img, self.img_size)
            img = img / 255.0  # Normalize to [0,1]
            
            # One-hot encode the label
            label = tf.one_hot(label, self.num_classes)
            return img, label
        
        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
        dataset = dataset.map(_process_path, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Apply augmentation if training
        if is_training:
            dataset = dataset.map(self._augment_image, num_parallel_calls=tf.data.AUTOTUNE)
            
        # Batch and prefetch
        dataset = dataset.batch(self.batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset
    
    # Add this augmentation function
    def _augment_image(self, image, label):
        """Apply data augmentation to images"""
        # Flip left to right randomly
        image = tf.image.random_flip_left_right(image)
        
        # Random brightness/contrast
        image = tf.image.random_brightness(image, 0.1)
        image = tf.image.random_contrast(image, 0.8, 1.2)
        
        # Make sure values are still in [0, 1]
        image = tf.clip_by_value(image, 0, 1)
        
        return image, label
    
    def get_train_data(self, augmentation=True):
        """
        Get the training data generator or dataset
        
        Args:
            augmentation: Whether to apply data augmentation (default: True)
        
        Returns:
            A data generator or dataset for training data
        """
        if self.use_train_val_split:
            return self._create_dataset_from_paths(self.train_files, self.train_labels, is_training=augmentation)
        else:
            return self._create_train_generator(augmentation)
    
    def get_val_data(self):
        """
        Get the validation data
        
        Returns:
            A data generator or dataset for validation data
        """
        if self.use_train_val_split:
            return self._create_dataset_from_paths(self.val_files, self.val_labels, is_training=False)
        else:
            try:
                return self._create_val_generator_from_array()
            except Exception as e:
                print(f"Error creating validation generator: {e}")
                print("Trying alternative method...")
                return self._create_val_generator_alternative()
    
    def get_class_weights(self):
        """
        Calculate class weights to handle imbalanced classes
        
        Returns:
            Dictionary of class weights
        """
        # Count samples per class
        class_counts = {}
        total_samples = 0
        
        for class_name in self.class_names:
            class_dir = os.path.join(self.train_dir, class_name)
            count = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
            class_counts[self.class_to_idx[class_name]] = count
            total_samples += count
        
        # Calculate class weights inversely proportional to frequency
        class_weights = {}
        for class_idx, count in class_counts.items():
            class_weights[class_idx] = total_samples / (len(class_counts) * count)
        
        return class_weights


# Example usage
if __name__ == "__main__":
    # Example usage to test the data loader
    train_dir = "../datasets/train"
    val_dir = "../datasets/val"
    
    data_loader = DataLoader(train_dir, val_dir)
    
    # Get training data with augmentation
    train_gen = data_loader.get_train_data(augmentation=True)
    print(f"Training data: {train_gen.n} images, {train_gen.batch_size} batch size")
    
    # Get a batch to test
    x_batch, y_batch = next(iter(train_gen))
    print(f"Batch shape: {x_batch.shape}, {y_batch.shape}")
    
    # Calculate class weights
    class_weights = data_loader.get_class_weights()
    print("Class weights:", class_weights)
    
    # Try to get validation data
    val_data = data_loader.get_val_data()
    if val_data is not None:
        for x_val, y_val in val_data.take(1):
            print(f"Validation batch shape: {x_val.shape}, {y_val.shape}")