import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import argparse
import json
import random
from PIL import Image

# Import local modules
from data_loader import DataLoader

def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate a trained Hindi character classification model')
    parser.add_argument('--model_path', type=str, default=None, help='Path to trained model file (.h5)')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for evaluation')
    parser.add_argument('--img_size', type=int, nargs=2, default=[128, 128], help='Image dimensions (height width)')
    parser.add_argument('--save_dir', type=str, default=None, help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # If model_path is not provided, find the most recent model
    if args.model_path is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        model_dir = os.path.join(base_dir, 'saved_models')
        model_files = [f for f in os.listdir(model_dir) if f.endswith('.h5')]
        if model_files:
            # Sort by modification time, most recent first
            model_files.sort(key=lambda x: os.path.getmtime(os.path.join(model_dir, x)), reverse=True)
            args.model_path = os.path.join(model_dir, model_files[0])
            print(f"Using most recent model: {args.model_path}")
        else:
            raise ValueError("No model files found and no model_path provided.")
            
    # If save_dir is not provided, create a default directory
    if args.save_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        args.save_dir = os.path.join(base_dir, 'evaluation_results')
        os.makedirs(args.save_dir, exist_ok=True)
        
    return args

def evaluate_model(model, val_data, class_names):
    """
    Evaluate model performance on validation data
    
    Args:
        model: Trained Keras model
        val_data: TensorFlow dataset containing validation data
        class_names: List of class names
        
    Returns:
        Dictionary containing evaluation metrics
    """
    print("Evaluating model performance...")
    
    # Get predictions and true labels from validation data
    all_predictions = []
    all_labels = []
    
    # Process each batch in the validation dataset
    for images, labels in val_data:
        pred = model.predict(images)
        
        # Convert predictions to class indices
        pred_classes = np.argmax(pred, axis=1)
        
        # Check if labels are not empty
        if labels.shape[1] > 0:
            true_classes = np.argmax(labels, axis=1)
            all_labels.extend(true_classes)
        else:
            # If no labels, we can't compute accuracy metrics
            print("WARNING: No valid labels found in validation data!")
            return {
                'confusion_matrix': None,
                'classification_report': None,
                'accuracy': None,
                'macro_precision': None,
                'macro_recall': None,
                'macro_f1': None
            }
            
        all_predictions.extend(pred_classes)
    
    # If we have no predictions or labels, return None
    if not all_predictions or not all_labels:
        print("ERROR: No predictions or labels could be generated!")
        return {
            'confusion_matrix': None,
            'classification_report': None,
            'accuracy': None,
            'macro_precision': None,
            'macro_recall': None,
            'macro_f1': None
        }
        
    # Calculate metrics
    print("\nClassification Report:")
    try:
        report = classification_report(all_labels, all_predictions, 
                                      target_names=class_names, 
                                      output_dict=True)
        print(classification_report(all_labels, all_predictions, 
                                   target_names=class_names))
                                   
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Calculate overall metrics
        accuracy = report['accuracy']
        macro_precision = report['macro avg']['precision']
        macro_recall = report['macro avg']['recall']
        macro_f1 = report['macro avg']['f1-score']
        
        print(f"\nOverall Metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro Precision: {macro_precision:.4f}")
        print(f"Macro Recall: {macro_recall:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        
        return {
            'confusion_matrix': cm,
            'classification_report': report,
            'accuracy': accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1
        }
    except ValueError as e:
        print(f"Error computing metrics: {e}")
        print("Continuing with visualization only...")
        return {
            'confusion_matrix': None,
            'classification_report': None,
            'accuracy': None,
            'macro_precision': None,
            'macro_recall': None,
            'macro_f1': None
        }

def visualize_predictions(model, val_data, img_size, class_names, save_dir, num_samples=16):
    """
    Visualize model predictions on random samples from the validation data
    
    Args:
        model: Trained Keras model
        val_data: TensorFlow dataset containing validation data
        img_size: Image dimensions (height, width)
        class_names: List of class names
        save_dir: Directory to save visualization results
        num_samples: Number of samples to visualize
    """
    # Get a batch of validation data
    for images, labels in val_data.take(1):
        break
    
    # Select random samples
    indices = np.random.choice(images.shape[0], size=min(num_samples, images.shape[0]), replace=False)
    selected_imgs = images.numpy()[indices]
    selected_labels = labels.numpy()[indices]
    
    # Create figure
    rows = int(np.ceil(num_samples / 4))
    fig, axs = plt.subplots(rows, 4, figsize=(16, rows * 4))
    axs = axs.flatten() if num_samples > 4 else [axs]
    
    for i, img_array in enumerate(selected_imgs):
        if i < len(axs):
            # Convert grayscale to RGB if needed
            if len(img_array.shape) == 2:
                img_array = np.stack((img_array,) * 3, axis=-1)
                
            # Make prediction
            pred = model.predict(np.expand_dims(img_array, axis=0))[0]
            pred_class_idx = np.argmax(pred)
            pred_class = class_names[pred_class_idx]
            confidence = pred[pred_class_idx]
            
            # Display image and prediction
            axs[i].imshow(img_array)
            axs[i].set_title(f"Predicted: {pred_class}\nConfidence: {confidence:.2f}")
            axs[i].axis('off')
    
    # Hide unused subplots
    for j in range(i + 1, len(axs)):
        axs[j].axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'prediction_samples.png'))
    plt.show()

def plot_confusion_matrix(cm, class_names, save_dir):
    """
    Plot and save the confusion matrix
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_dir: Directory to save the plot
    """
    plt.figure(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(xticks_rotation='vertical', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.show()

def plot_top_misclassifications(results, class_names, save_dir, top_n=10):
    """
    Plot the top N most confused class pairs
    
    Args:
        results: Dictionary containing evaluation results
        class_names: List of class names
        save_dir: Directory to save the plot
        top_n: Number of top confused pairs to show
    """
    cm = results['confusion_matrix']
    # Set diagonal to 0 to ignore correct classifications
    np.fill_diagonal(cm, 0)
    
    # Find the top confused pairs
    confused_pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                confused_pairs.append((class_names[i], class_names[j], cm[i, j]))
    
    # Sort by number of misclassifications (descending)
    confused_pairs.sort(key=lambda x: x[2], reverse=True)
    
    # Plot the top N confused pairs
    top_confused = confused_pairs[:top_n]
    
    plt.figure(figsize=(10, 8))
    labels = [f"{true}->{pred}" for true, pred, _ in top_confused]
    values = [count for _, _, count in top_confused]
    
    bars = plt.barh(range(len(top_confused)), values, color='skyblue')
    plt.yticks(range(len(top_confused)), labels)
    plt.xlabel('Number of misclassifications')
    plt.title(f'Top {top_n} Most Confused Class Pairs')
    
    # Add the values on the bars
    for i, bar in enumerate(bars):
        plt.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                str(int(values[i])), ha='left', va='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'top_confused_pairs.png'))
    plt.show()

def main():
    # Parse arguments
    args = parse_args()
    
    # Define paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    train_dir = os.path.join(base_dir, 'datasets', 'train')
    val_dir = None  # Set to None to use train-val split
    
    # Initialize data loader
    print("Initializing data loader...")
    data_loader = DataLoader(
        train_dir, 
        val_dir, 
        img_size=tuple(args.img_size), 
        batch_size=args.batch_size,
        validation_split=0.2
    )
    class_names = data_loader.class_names
    num_classes = data_loader.num_classes
    
    # Get validation data
    val_data = data_loader.get_val_data()
    
    # Load the model
    print(f"Loading model from {args.model_path}...")
    model = load_model(args.model_path)
    model.summary()
    
    # Evaluate the model
    results = evaluate_model(model, val_data, class_names)
    
    # Visualize predictions
    visualize_predictions(model, val_data, tuple(args.img_size), class_names, args.save_dir)
    
    # Only plot confusion matrix if available
    if results['confusion_matrix'] is not None:
        plot_confusion_matrix(results['confusion_matrix'], class_names, args.save_dir)
        plot_top_misclassifications(results, class_names, args.save_dir)
    else:
        print("Skipping confusion matrix and misclassification plots as no valid metrics were computed")
    
    # Save evaluation results
    results_path = os.path.join(args.save_dir, 'evaluation_results.json')
    with open(results_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        
        # Only include metrics that exist
        for key in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']:
            if results[key] is not None:
                json_results[key] = float(results[key])
            else:
                json_results[key] = None
                
        json_results['classification_report'] = results['classification_report']
        
        # Add confusion matrix if available
        if results['confusion_matrix'] is not None:
            json_results['confusion_matrix'] = results['confusion_matrix'].tolist()
        else:
            json_results['confusion_matrix'] = None
            
        json.dump(json_results, f, indent=4)
    
    print(f"\nEvaluation completed. Results saved to {args.save_dir}")

if __name__ == "__main__":
    main()