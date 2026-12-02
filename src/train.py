from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import build_dataloaders
from model import ChineseCharacterCNN


# Configuration
EPOCHS = 20
LEARNING_RATE = 5e-4

MODEL_PATH = Path(__file__).resolve().parent / "best_model.pth"


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        # Calculate accuracy
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def evaluate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def main():

    # Select device
    device = get_device()

    print("Using device:", device)

    # Load dataset
    loaders = build_dataloaders()

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # Initialize model
    model = ChineseCharacterCNN(
        num_classes=loaders["num_classes"]
    ).to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = 0.0

    print("\n========== TRAINING ==========")

    for epoch in range(EPOCHS):

        # Training
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Validation
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy:.2%}"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.2%}"
        )

        # Save the best model
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            torch.save(model.state_dict(), MODEL_PATH)

            print("Best model saved!")

    print("\n========== TRAINING FINISHED ==========")
    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    main()

