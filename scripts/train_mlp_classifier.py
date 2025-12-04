"""
Train an MLP classifier for big category prediction.

This script trains a supervised neural network that takes CLIP
embeddings as input and predicts the big category (13 classes) for
LEGO parts. It uses the pre-computed embeddings from the training
dataset and the category labels from the CSV metadata.

Usage:
    python scripts/train_mlp_classifier.py \\
        --embeddings models/embeddings.pt \\
        --dataset-index models/dataset_index.json \\
        --labels-csv data/lego_part_categories_big.csv \\
        --output models/mlp_classifier.pt \\
        --epochs 50 --batch-size 64 --learning-rate 0.001
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm


class MLPClassifier(nn.Module):
    """Multi-Layer Perceptron for category classification."""

    def __init__(self, input_dim=768, hidden_dim1=256, hidden_dim2=128,
                 num_classes=13, dropout=0.3):
        super(MLPClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(hidden_dim2, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        return x


class EmbeddingDataset(Dataset):
    """Dataset that pairs embeddings with their big category labels."""

    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


def load_category_metadata(csv_path):
    """Load part number to big category mapping from CSV."""
    df = pd.read_csv(csv_path)
    part_to_bigcat = {}
    for _, row in df.iterrows():
        part_num = str(row['ID'])
        bigcat = row['bigcat']
        part_to_bigcat[part_num] = bigcat
    return part_to_bigcat


def load_embeddings_and_labels(embeddings_path, dataset_index_path, csv_path):
    """Load embeddings and create corresponding big category labels."""
    print("Loading embeddings...")
    data = torch.load(embeddings_path)
    embeddings_list = data['embeddings'].float()  # Convert to float32
    part_numbers = data['labels']

    print("Loading category metadata...")
    part_to_bigcat = load_category_metadata(csv_path)

    # Get unique big categories and create mapping
    unique_bigcats = sorted(set(part_to_bigcat.values()))
    bigcat_to_idx = {cat: idx for idx, cat in enumerate(unique_bigcats)}
    idx_to_bigcat = {idx: cat for cat, idx in bigcat_to_idx.items()}

    print(f"Found {len(unique_bigcats)} unique big categories:")
    for idx, cat in sorted(idx_to_bigcat.items()):
        print(f"  {idx}: {cat}")

    # Create labels for each embedding
    print("\nCreating labels for embeddings...")
    labels = []
    valid_embeddings = []
    missing_parts = set()

    for i, part_num in enumerate(tqdm(part_numbers, desc="Processing")):
        if part_num in part_to_bigcat:
            bigcat = part_to_bigcat[part_num]
            label_idx = bigcat_to_idx[bigcat]
            labels.append(label_idx)
            valid_embeddings.append(embeddings_list[i])
        else:
            missing_parts.add(part_num)

    if missing_parts:
        msg = f"\nWarning: {len(missing_parts)} parts not in CSV"
        print(msg)
        parts_list = sorted(list(missing_parts))
        if len(missing_parts) > 10:
            print(f"  {parts_list[:10]}...")
        else:
            print(f"  {parts_list}")

    embeddings_tensor = torch.stack(valid_embeddings)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    print(f"\nDataset size: {len(valid_embeddings)} samples")
    print(f"Embedding dimension: {embeddings_tensor.shape[1]}")

    return embeddings_tensor, labels_tensor, bigcat_to_idx, idx_to_bigcat


def train_mlp(model, train_loader, criterion, optimizer, device):
    """Train the MLP for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for embeddings, labels in tqdm(train_loader, desc="Training"):
        embeddings, labels = embeddings.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(embeddings)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def validate_mlp(model, val_loader, criterion, device):
    """Validate the MLP."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for embeddings, labels in tqdm(val_loader, desc="Validating"):
            embeddings, labels = embeddings.to(device), labels.to(device)

            outputs = model(embeddings)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / len(val_loader)
    accuracy = 100. * correct / total
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(
        description="Train MLP classifier for big category prediction")
    parser.add_argument("--embeddings", type=str,
                        default="models/embeddings.pt",
                        help="Path to embeddings file")
    parser.add_argument("--dataset-index", type=str,
                        default="models/dataset_index.json",
                        help="Path to dataset index JSON")
    parser.add_argument("--labels-csv", type=str,
                        default="data/lego_part_categories_big.csv",
                        help="Path to CSV with part categories")
    parser.add_argument("--output", type=str,
                        default="models/mlp_classifier.pt",
                        help="Output path for trained model")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for training")
    parser.add_argument("--learning-rate", type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument("--val-split", type=float, default=0.2,
                        help="Validation split ratio")
    parser.add_argument("--hidden-dim1", type=int, default=256,
                        help="First hidden layer dimension")
    parser.add_argument("--hidden-dim2", type=int, default=128,
                        help="Second hidden layer dimension")
    parser.add_argument("--dropout", type=float, default=0.3,
                        help="Dropout rate")

    args = parser.parse_args()

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    result = load_embeddings_and_labels(
        args.embeddings, args.dataset_index, args.labels_csv
    )
    embeddings, labels, bigcat_to_idx, idx_to_bigcat = result

    # Split into train/validation
    dataset_size = len(embeddings)
    val_size = int(dataset_size * args.val_split)
    train_size = dataset_size - val_size

    indices = torch.randperm(dataset_size)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_embeddings = embeddings[train_indices]
    train_labels = labels[train_indices]
    val_embeddings = embeddings[val_indices]
    val_labels = labels[val_indices]

    print(f"\nTrain set: {train_size} samples")
    print(f"Validation set: {val_size} samples")

    # Create datasets and loaders
    train_dataset = EmbeddingDataset(train_embeddings, train_labels)
    val_dataset = EmbeddingDataset(val_embeddings, val_labels)

    train_loader = DataLoader(train_dataset,
                              batch_size=args.batch_size,
                              shuffle=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=args.batch_size,
                            shuffle=False)

    # Initialize model
    input_dim = embeddings.shape[1]
    num_classes = len(bigcat_to_idx)
    model = MLPClassifier(
        input_dim=input_dim,
        hidden_dim1=args.hidden_dim1,
        hidden_dim2=args.hidden_dim2,
        num_classes=num_classes,
        dropout=args.dropout
    ).to(device)

    print("\nModel architecture:")
    print(f"  Input: {input_dim}")
    print(f"  Hidden 1: {args.hidden_dim1}")
    print(f"  Hidden 2: {args.hidden_dim2}")
    print(f"  Output: {num_classes}")
    print(f"  Dropout: {args.dropout}")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    best_val_acc = 0

    for epoch in range(args.epochs):
        print(f"\n--- Epoch {epoch + 1}/{args.epochs} ---")

        train_loss, train_acc = train_mlp(
            model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_mlp(
            model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print("New best validation accuracy! Saving model...")
            torch.save({
                'model_state_dict': model.state_dict(),
                'bigcat_to_idx': bigcat_to_idx,
                'idx_to_bigcat': idx_to_bigcat,
                'input_dim': input_dim,
                'hidden_dim1': args.hidden_dim1,
                'hidden_dim2': args.hidden_dim2,
                'num_classes': num_classes,
                'dropout': args.dropout,
                'best_val_acc': best_val_acc
            }, args.output)

    print("\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {args.output}")


if __name__ == "__main__":
    main()
