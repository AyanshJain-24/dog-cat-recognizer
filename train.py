import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from PIL import ImageFile
import torch.nn as nn
from torchvision import models
import time

ImageFile.LOAD_TRUNCATED_IMAGES = True

print("Setting up the assembly line")

data_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485 , 0.456 , 0.406],
        std=[0.229 , 0.224 , 0.225]
    )
])

print("Loading the dataset...")
full_dataset = datasets.ImageFolder(root="./PetImages", transform=data_transform)

print("spilitting dataset into train and validation")

total_size = len(full_dataset)
train_size = int(0.8 * total_size)
val_size = total_size - train_size

train_dataset , val_dataset = random_split(full_dataset , [train_size , val_size])

print("packing the dataloader")
train_loader = DataLoader(train_dataset , batch_size=32 , shuffle=True)
val_loader = DataLoader(val_dataset , batch_size=32 , shuffle=False)

# print("\n--- Pipeline Audit ---")
# print(f"Total Images      : {total_size:,}")
# print(f"Training Pile     : {train_size:,} images (80%)")
# print(f"Testing Pile      : {val_size:,} images (20%)")
# print(f"Classes Found     : {full_dataset.classes}")
# print(f"Class Dictionary  : {full_dataset.class_to_idx}")

# # Fetch one batch to prove it works
# images, labels = next(iter(train_loader))
# print("\n--- First Batch Check ---")
# print(f"Batch Image Shape : {images.shape} -> [Batch, Channels, Height, Width]")
# print(f"Batch Label Shape : {labels.shape}")


print("model architecture setup")

# 1. Define the weights enum
weights = models.ResNet18_Weights.DEFAULT

# 2. Pass it with an 's' -> weights=weights
model = models.resnet18(weights=weights)

for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Linear(in_features=num_features , out_features=2)

# 4. Audit parameter status
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = total_params - trainable_params

print(f"Total Model Parameters : {total_params:,}")
print(f"Frozen Base Parameters : {frozen_params:,} (Untouched)")
print(f"Trainable Parameters   : {trainable_params:,} (Only the new head)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Compute Device Selected: {device}")

# Move the model to the target hardware
model = model.to(device)

# 6. Test forward pass with one actual batch from our DataLoader
sample_images, sample_labels = next(iter(train_loader))
sample_images = sample_images.to(device)

with torch.no_grad():
    sample_outputs = model(sample_images)

print(f"\nBatch Output Logits Shape: {sample_outputs.shape} -> [32 images, 2 class scores]")
print(f"Sample Raw Logits (First Image): {sample_outputs[0].tolist()}")




print("training and validation loop setup")
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.fc.parameters() , lr=0.001)

num_epochs = 3

print(f"Starting training on {device} for {num_epochs} epochs...\n")


for epoch in range(num_epochs):
    start_time = time.time()

    model.train()
    running_train_loss = 0.0
    correct_train = 0
    total_train = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        # Track training statistics
        running_train_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct_train += torch.sum(preds == labels.data).item()
        total_train += labels.size(0)
        
        # Progress indicator every 150 batches
        if (batch_idx + 1) % 150 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] | Batch [{batch_idx+1}/{len(train_loader)}] | Current Batch Loss: {loss.item():.4f}")
            
    epoch_train_loss = running_train_loss / total_train
    epoch_train_acc = (correct_train / total_train) * 100.0
    
    # ---------------------------------------------
    # VALIDATION PHASE
    # ---------------------------------------------
    model.eval()  # Set model to evaluation mode
    running_val_loss = 0.0
    correct_val = 0
    total_val = 0
    
    with torch.no_grad():  # No gradients needed for evaluation
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_val_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_val += torch.sum(preds == labels.data).item()
            total_val += labels.size(0)
            
    epoch_val_loss = running_val_loss / total_val
    epoch_val_acc = (correct_val / total_val) * 100.0
    elapsed_time = time.time() - start_time
    
    print("-" * 65)
    print(f"Epoch {epoch+1}/{num_epochs} Complete in {elapsed_time:.1f}s")
    print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}%")
    print(f"Val Loss  : {epoch_val_loss:.4f} | Val Acc  : {epoch_val_acc:.2f}%")
    print("-" * 65 + "\n")

# 4. Save the trained weights to disk
save_path = "cat_dog_resnet18.pth"
torch.save(model.state_dict(), save_path)
print(f"Model weights saved successfully to '{save_path}'!")