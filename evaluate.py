import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from tqdm import tqdm
import os
from PIL import Image
import ssl

# Fix SSL issue
ssl._create_default_https_context = ssl._create_unverified_context

# Configuration
BATCH_SIZE = 32
DATA_DIR = "data"
MODEL_PATH = "best_model.pth"

def get_transforms():
    """Test transforms - NO augmentation for evaluation"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

def load_test_data():
    """Load test dataset"""
    test_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, 'test'), 
        transform=get_transforms()
    )
    
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return test_loader, test_dataset.classes

def load_model():
    """Load the trained model"""
    # Create same architecture as training
    try:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    except:
        model = models.resnet50(weights=None)
    
    model.fc = nn.Linear(model.fc.in_features, 2)
    
    # Load trained weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()  # Set to evaluation mode
    
    return model

def evaluate_on_test_set():
    """Evaluate model on entire test dataset"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model and data
    model = load_model()
    model.to(device)
    
    test_loader, class_names = load_test_data()
    print(f"Classes: {class_names}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Evaluate
    all_preds = []
    all_labels = []
    correct = 0
    total = 0
    
    print("\nEvaluating on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate accuracy
    accuracy = 100 * correct / total
    print(f'\nTest Accuracy: {accuracy:.2f}%')
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    return accuracy

def classify_single_image(image_path):
    """
    🔥 MAIN FEATURE: Classify ANY chest X-ray image!
    
    Args:
        image_path (str): Path to your X-ray image
    
    Returns:
        prediction, confidence, class_name
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = load_model()
    model.to(device)
    
    # Load and preprocess image
    try:
        image = Image.open(image_path).convert('RGB')
        transform = get_transforms()
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence_scores = probabilities[0] * 100  # Convert to percentages
            _, predicted = torch.max(outputs, 1)
        
        class_names = ['normal', 'pneumonia']
        pred_class = class_names[predicted.item()]
        confidence = confidence_scores[predicted].item()
        
        # Display results
        print(f"\n🏥 CHEST X-RAY ANALYSIS")
        print(f"=" * 40)
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Prediction: {pred_class.upper()}")
        print(f"Confidence: {confidence:.1f}%")
        print(f"\nDetailed scores:")
        for i, class_name in enumerate(class_names):
            print(f"  {class_name}: {confidence_scores[i]:.1f}%")
        print(f"=" * 40)
        
        # Show image with prediction
        plt.figure(figsize=(10, 6))
        
        plt.subplot(1, 2, 1)
        plt.imshow(image, cmap='gray')
        plt.title(f'Input X-ray')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        colors = ['lightcoral' if pred_class == 'pneumonia' else 'lightblue', 
                 'lightblue' if pred_class == 'pneumonia' else 'lightcoral']
        bars = plt.bar(class_names, confidence_scores.cpu().numpy(), color=colors)
        plt.title(f'Prediction: {pred_class.upper()} ({confidence:.1f}%)')
        plt.ylabel('Confidence (%)')
        plt.ylim(0, 100)
        
        # Add percentage labels on bars
        for bar, score in zip(bars, confidence_scores.cpu().numpy()):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{score:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'prediction_{os.path.basename(image_path)}.png')
        plt.show()
        
        return pred_class, confidence, confidence_scores.cpu().numpy()
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None, None

def batch_classify_folder(folder_path):
    """Classify all images in a folder"""
    if not os.path.exists(folder_path):
        print(f"Folder not found: {folder_path}")
        return
    
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(folder_path) 
                   if f.lower().endswith(image_extensions)]
    
    if not image_files:
        print(f"No image files found in {folder_path}")
        return
    
    print(f"\nClassifying {len(image_files)} images...")
    results = []
    
    for img_file in image_files:
        img_path = os.path.join(folder_path, img_file)
        pred, conf, scores = classify_single_image(img_path)
        if pred:
            results.append({
                'filename': img_file,
                'prediction': pred,
                'confidence': conf,
                'normal_score': scores[0],
                'pneumonia_score': scores[1]
            })
    
    # Summary
    print(f"\n📊 BATCH CLASSIFICATION SUMMARY")
    print(f"=" * 50)
    normal_count = sum(1 for r in results if r['prediction'] == 'normal')
    pneumonia_count = len(results) - normal_count
    
    print(f"Total images: {len(results)}")
    print(f"Normal: {normal_count}")
    print(f"Pneumonia: {pneumonia_count}")
    print(f"=" * 50)
    
    return results

if __name__ == "__main__":
    import sys
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at {MODEL_PATH}")
        print("Train the model first using: python train.py")
        sys.exit(1)
    
    print("🏥 Medical Image Classifier - Evaluation Options:")
    print("1. Evaluate on test dataset")
    print("2. Classify single image")
    print("3. Batch classify folder")
    
    if len(sys.argv) > 1:
        # Command line usage
        if sys.argv[1] == "test":
            evaluate_on_test_set()
        elif sys.argv[1] == "image" and len(sys.argv) > 2:
            classify_single_image(sys.argv[2])
        elif sys.argv[1] == "folder" and len(sys.argv) > 2:
            batch_classify_folder(sys.argv[2])
    else:
        # Interactive mode
        choice = input("\nEnter choice (1/2/3): ").strip()
        
        if choice == "1":
            evaluate_on_test_set()
        elif choice == "2":
            image_path = input("Enter path to X-ray image: ").strip()
            classify_single_image(image_path)
        elif choice == "3":
            folder_path = input("Enter path to folder with X-ray images: ").strip()
            batch_classify_folder(folder_path)
        else:
            print("Invalid choice. Running test set evaluation...")
            evaluate_on_test_set()