import gradio as gr
import torch
from torchvision import transforms
from PIL import Image
import os

from model import RiceCNN, RICE_CLASSES


# Model yukle
model_path = os.path.join(os.path.dirname(__file__), "rice_cnn_model.pth")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model bulunamadi: {model_path}\nOnce modeli egitin!")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load(model_path, map_location=device, weights_only=False)

image_size = checkpoint.get('image_size', 128)
classes = checkpoint.get('classes', RICE_CLASSES)

print(f"Model yukleniyor...")
print(f"Image size: {image_size}")
print(f"Device: {device}")

# Model olustur ve yukle
model = RiceCNN(num_classes=len(classes), image_size=image_size)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

if 'val_acc' in checkpoint:
    print(f"Model accuracy: {checkpoint['val_acc']:.1f}%")

# Transform
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def predict_rice(image):
    """Pirinc turunu tahmin et."""
    try:
        if image is None:
            return {"Hata": "Goruntu yukleyin"}

        # PIL Image'a donustur
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Transform uygula
        input_tensor = transform(image).unsqueeze(0).to(device)

        # Tahmin
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)[0]

        # Sonuclari dondur
        result = {classes[i]: float(probs[i]) for i in range(len(classes))}
        return result

    except Exception as e:
        return {"Hata": str(e)}


# Gradio arayuzu
interface = gr.Interface(
    fn=predict_rice,
    inputs=gr.Image(type="pil", label="Pirinc Goruntusu"),
    outputs=gr.Label(num_top_classes=5, label="Tahmin"),
    title="Pirinc Turu Siniflandirici (Custom CNN)",
    description="Ozel CNN modeli ile Arborio, Basmati, Ipsala, Jasmine, Karacadag turlerini tanir.",
    examples=None,
    theme="soft"
)


if __name__ == "__main__":
    print("\nGradio baslatiliyor...")
    interface.launch(share=True)

