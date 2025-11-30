# Image Captioning with BLIP

A fine-tuned image captioning model using Salesforce's BLIP (Bootstrapping Language-Image Pre-training) on the Flickr8k dataset. The model generates natural language descriptions for images using vision-language pre-training.

## 📋 Overview

This project **fine-tunes** the pre-trained BLIP (Bootstrapping Language-Image Pre-training) model on the Flickr8k dataset and evaluates its performance on unseen images. BLIP is a Vision-Language Pre-training (VLP) model that has been pre-trained on large-scale image-text datasets. We adapt it to the Flickr8k domain through fine-tuning on 8,000 image-caption pairs.

**Note**: With only 1 epoch and 8k images, this is a **lightweight fine-tuning** or **domain adaptation** rather than extensive retraining. For production use, consider:

- Training for more epochs (3-5+)
- Using larger datasets (Flickr30k, COCO)
- Experimenting with learning rate schedules

## 🚀 Features

- Fine-tuning of pre-trained BLIP model on Flickr8k dataset
- Automated caption generation for new images
- Image preprocessing and enhancement techniques
- Evaluation on multiple datasets (Flickr8k, Flickr30k, random images)
- Visual display of generated captions with matplotlib
- Model checkpoint saving for inference

## 📦 Requirements

```bash
torch
torchvision
transformers
datasets
Pillow
pandas
numpy
matplotlib
kagglehub
```

Install dependencies:

```bash
pip install transformers datasets torch torchvision pillow pandas numpy matplotlib
```

## 🗂️ Dataset

The project uses three datasets:

1. **Flickr8k** (Training): 8,000 images with 5 captions each
2. **Random Images**: Custom dataset for generalization testing
3. **Flickr30k** (Testing): 30,000 images for evaluation

Dataset structure:

```
flickr8k/
├── Images/
└── captions.txt
```

## 🏗️ Model Architecture

- **Base Model**: `Salesforce/blip-image-captioning-base`
- **Input Size**: 224x224 pixels
- **Framework**: PyTorch + Hugging Face Transformers
- **Processor**: BlipProcessor for image and text preprocessing

## 🔧 Training Configuration

```python
Batch Size: 4
Learning Rate: 5e-5
Optimizer: AdamW
Epochs: 1
Max Sequence Length: 50
Gradient Clipping: 1.0
Beam Search: 4 beams
Repetition Penalty: 2.0
```

## 💻 Usage

### Training

```python
from transformers import BlipProcessor, BlipForConditionalGeneration
from torch.utils.data import DataLoader

# Load processor and model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Create dataset and dataloader
dataset = Flickr8kDataset(df, IMAGES_FOLDER, processor)
dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

# Training loop
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
for epoch in range(num_epochs):
    for batch in dataloader:
        outputs = model(
            pixel_values=batch['pixel_values'],
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['input_ids']
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
```

### Inference

```python
from PIL import Image

# Load image
image = Image.open("path/to/image.jpg").convert("RGB")

# Preprocess
inputs = processor(images=image, return_tensors="pt").to(device)

# Generate caption
model.eval()
with torch.no_grad():
    generated_ids = model.generate(
        pixel_values=inputs.pixel_values,
        max_length=50,
        num_beams=4,
        repetition_penalty=2.0
    )

# Decode caption
caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(caption)
```

### Image Preprocessing (Optional Enhancement)

```python
from PIL import ImageEnhance

def preprocess_image(img_path):
    image = Image.open(img_path).convert("RGB")
    image = image.resize((384, 384))
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(1.5)  # sharpen for better results
    return image
```

## 📊 Results

The model generates captions for various image types:

- Natural scenes and landscapes
- People and activities
- Objects and indoor scenes
- Random/diverse image collections

Sample outputs are visualized using matplotlib with the generated caption as the title.

## 💾 Model Saving

Save trained model:

```python
torch.save(model.state_dict(), "./blip_trained_model.pt")
```

Load trained model:

```python
model.load_state_dict(torch.load("./blip_trained_model.pt"))
model.eval()
```

## 🔍 Evaluation

The model is tested on:

1. **In-domain data**: Flickr8k validation images
2. **Out-of-domain data**: Random images with varying quality
3. **Similar domain**: Flickr30k images for generalization

## 📈 Training Monitoring

Training progress is logged every 50 steps:

```
Epoch [1], Step [0/2500], Loss: 2.3456, Avg: 2.3456
Epoch [1], Step [50/2500], Loss: 1.8923, Avg: 2.1234
...
```

## 🛠️ Optimization Techniques

- **Gradient Clipping**: Prevents exploding gradients (max_norm=1.0)
- **Beam Search**: Improves caption quality with 4 beams
- **Repetition Penalty**: Reduces repetitive words (penalty=2.0)
- **Image Sharpening**: Enhances low-resolution images

## 📝 Notes

- The notebook is designed to run on Kaggle with GPU support
- Training on full Flickr8k takes ~1 epoch for demonstration
- For production use, consider training for 3-5 epochs
- Adjust batch size based on available GPU memory

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Extended training with more epochs
- Hyperparameter tuning
- Additional evaluation metrics (BLEU, METEOR, CIDEr)
- Support for multilingual captions

## 📄 License

This project uses the pre-trained BLIP model from Salesforce Research, subject to their license terms.

## 🙏 Acknowledgments

- Salesforce Research for the BLIP model
- Flickr8k and Flickr30k dataset contributors
- Hugging Face Transformers library
- Kaggle for computational resources

## 📚 References

- [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086)
- [Hugging Face BLIP Documentation](https://huggingface.co/docs/transformers/model_doc/blip)
- [Flickr8k Dataset](http://hockenmaier.cs.illinois.edu/DenotationGraph/)

## 📧 Contact

For questions or suggestions, please open an issue in the repository.
