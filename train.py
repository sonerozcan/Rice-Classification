import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
import os

from model import RiceCNN, RICE_CLASSES


# Konfigurasyon
CONFIG = {
    'data_dir': './Rice_Image_Dataset',
    'batch_size': 64,
    'epochs': 15,
    'image_size': 128,
    'learning_rate': 0.001,
    'train_split': 0.8,
    'num_workers': 2
}


def get_transforms(image_size):
    """Egitim ve dogrulama transform'larini dondur."""
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


def train_epoch(model, loader, criterion, optimizer, device):
    """Bir epoch egitim."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Egitim', leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.1f}%'})
    
    return running_loss / len(loader), 100. * correct / total


def validate(model, loader, criterion, device):
    """Dogrulama."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Dogrulama', leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(loader), 100. * correct / total


def main():
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Transforms
    train_transform, val_transform = get_transforms(CONFIG['image_size'])
    
    # Dataset
    print("Veri seti yukleniyor...")
    full_dataset = datasets.ImageFolder(CONFIG['data_dir'], transform=train_transform)
    
    # Train/Val split
    train_size = int(CONFIG['train_split'] * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    val_dataset.dataset.transform = val_transform
    
    print(f"Egitim: {len(train_dataset)}, Dogrulama: {len(val_dataset)}")
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], 
                              shuffle=True, num_workers=CONFIG['num_workers'], pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'],
                            shuffle=False, num_workers=CONFIG['num_workers'], pin_memory=True)
    
    # Model
    model = RiceCNN(num_classes=len(RICE_CLASSES), image_size=CONFIG['image_size'])
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parametreleri: {total_params:,}")
    
    # Loss, Optimizer, Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    # Training
    best_val_acc = 0.0
    
    print(f"\nEgitim basliyor ({CONFIG['epochs']} epoch)...")
    for epoch in range(CONFIG['epochs']):
        print(f"\nEpoch [{epoch+1}/{CONFIG['epochs']}]")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'classes': RICE_CLASSES,
                'image_size': CONFIG['image_size'],
                'model_type': 'custom_cnn'
            }, 'rice_cnn_model.pth')
            print(f"  [*] Model kaydedildi! (Val Acc: {val_acc:.2f}%)")
    
    print(f"\nEgitim tamamlandi! En iyi accuracy: {best_val_acc:.2f}%")


if __name__ == "__main__":
    main()

