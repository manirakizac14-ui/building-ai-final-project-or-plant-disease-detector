# AI-Powered Plant Disease Detector

Final project for the Building AI course

## Summary

This project is an AI-based mobile app that allows farmers to take a photo of a plant leaf with their smartphone, and the system identifies common diseases (like blight, rust, or powdery mildew) in crops such as tomatoes, potatoes, or corn. It provides early detection, suggests treatments, and helps prevent crop loss—especially useful in developing regions where expert agronomists are scarce.

The goal is to make advanced AI accessible to small-scale farmers, improving food security and reducing pesticide overuse.

## Background

Agriculture faces huge losses from plant diseases—up to 40% of global crops annually, according to FAO reports. In many areas, farmers lack quick access to experts, leading to late detection and widespread damage.

This idea solves:
- **Problem 1**: Difficulty in early disease identification for non-experts.
- **Problem 2**: Overuse of chemicals due to uncertainty (farmers spray preventively).
- **Problem 3**: Limited access to agricultural extension services in rural areas.

It's common in regions like Africa, India, and parts of Asia. My personal motivation is sustainable farming—AI can democratize knowledge and reduce environmental impact. This topic is important because climate change is increasing disease prevalence.

## How is it used?

Users (primarily farmers or gardeners) open the app, take a photo of a suspicious leaf, and upload it. The AI processes the image in seconds and returns:
- Disease name (or "healthy").
- Confidence level.
- Simple treatment recommendations (e.g., "Remove affected leaves" or "Apply organic fungicide").

It works offline for basic detection (using a lightweight model) and online for more accurate results. Needed in field environments (farms, greenhouses) with just a smartphone—no internet always required.

Images will make your README look nice!

![Example of leaf disease detection](https://upload.wikimedia.org/wikipedia/commons/thumb/4/49/Tomato_late_blight.jpg/800px-Tomato_late_blight.jpg)

(Example image of tomato late blight from Wikimedia)

Here's a simple code example of how the core model could work (using transfer learning with a pre-trained CNN):

```python
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image

# Load pre-trained model (e.g., ResNet) and fine-tune for plant diseases
model = models.resnet50(pretrained=True)
# ... (add custom layers for ~38 disease classes from PlantVillage dataset)
model.eval()

def predict_disease(image_path):
    img = Image.open(image_path)
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    input_tensor = preprocess(img).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
    # Return top prediction
    return "Late Blight (90% confidence)"  # Example output

# Example usage
print(predict_disease("leaf_photo.jpg"))
