import numpy as np
import pandas as pd
import glob
import torch
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset, Subset
from tqdm import tqdm #for fancy loading bar terminal graphics
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from early_stopper import EarlyStopper
from feature_transformer import FeatureTransformer
from multiclass_focal_loss import MultiClassFocalLoss

import label_mapper

#allow PyTorch to be run on GPU if available for faster training
print("pytorch version: " + torch.__version__)
print("cuda version: " + str(torch.version.cuda))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#hyperparameters for training the model
learning_rate = 0.001
dropout = 0.3
batch_size = 128
max_epochs = 50
embed_dim = 32
head_count = 4
encode_layer_count = 3

#read in only the first csv file from the data et
#df = pd.read_csv("MERGED_CSV/Merged01.csv", usecols=features + ["Label"])
#read in many csv files from the dataset
csv_files = glob.glob('CIC_IOT_Dataset2023/Merged*.csv')
file_chunks = []
for file in csv_files:
    with pd.read_csv(file, chunksize = 100000) as reader:
        for chunk in reader:
            #chunk = chunk[features + ["Label"]]
            chunk.drop(
                columns=["HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP", "DHCP", "ARP",
                         "ICMP", "IPv", "LLC"],
                inplace=True
            )
            file_chunks.append(chunk)
df = pd.concat(file_chunks, ignore_index=True)

#use if all features of the imported dataset will be included (except labels)
features = df.columns.tolist()
features.remove("Label")

#clean data of infinite or nan values
print("NaN?", df.isna().sum().sum())
print("INF? ", np.isinf(df.select_dtypes(include=[np.number]).to_numpy()).sum())
df.replace([np.inf, -np.inf], np.nan, inplace=True).dropna(inplace=True)
print("Dropping INF/NaN...")
print("NaN?", df.isna().sum().sum())
print("INF? ", np.isinf(df.select_dtypes(include=[np.number]).to_numpy()).sum())

#map string labels to integer values and further clean dataset based on bad labels
label_map = label_mapper.get_8_class_int_labels()
data = torch.tensor(df[features].values, dtype=torch.float32)
labels = torch.tensor(df["Label"].map(label_map).values, dtype=torch.long)
print("Bad Labels: ", (labels < 0).sum().item())
data = data[labels>=0]
labels = labels[labels>=0]

dataset = TensorDataset(
    data,
    labels
)

#stratify split datasets (80/10/10) to ensure underrepresented classes are present.
train_idx, temp_idx, _, temp_labels = train_test_split(
    list(range(len(dataset))),
    dataset.tensors[1],
    test_size=0.2,
    stratify=dataset.tensors[1],
    random_state=42
)
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.5,
    stratify=temp_labels,
    random_state=42
)

train_set = Subset(dataset, train_idx)
val_set = Subset(dataset, val_idx)
test_set = Subset(dataset, test_idx)

mean = dataset.tensors[0][train_idx].mean(dim=0, keepdim=True)
std = dataset.tensors[0][train_idx].std(dim=0, keepdim=True) + 1e-8

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, drop_last=True)
val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=True, drop_last=True)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=True, drop_last=True)

#initialize model to be used
model = FeatureTransformer(embed_dim, head_count, encode_layer_count, len(features), len(labels.unique()), dropout, mean, std)
model.to(device)

early_stopper = EarlyStopper(patience=3, min_delta=0.01)

class_weights = torch.tensor(
    compute_class_weight(class_weight="balanced", classes=np.unique(dataset.tensors[1][train_idx]),
                         y=dataset.tensors[1][train_idx]), dtype=torch.float32
)
#loss function for optimizing classification that heavily
# penalizes confident, incorrect predictions.
#criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)
#loss function so focus is put on difficult misclassified classes.
criterion = MultiClassFocalLoss(class_weights, gamma=2.0)
criterion.to(device)

#Adam optimizer adjusts learning rate per weight in node, allowing for dynamic
#larger learning steps in some areas, and smaller learning steps in others.
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
#tracks metric (val_loss) and forces learning rate to decrease if metric
#does not improve over patience number of epochs
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)

def train(model, train_loader, criterion, optimizer, schedular = None, device = "cpu"):
    running_loss = 0
    for batch_index, (data, targets) in enumerate(tqdm(train_loader, colour='green')):
        if batch_index == 400000:
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "batch_idx": batch_index
            }, "debug_checkpoint.pt")

        # Move data and targets to the device (GPU/CPU)
        data = data.to(device)
        # Forward pass: compute the model output
        scores = model(data)
        targets = targets.to(device)
        loss = criterion(scores, targets)
        running_loss += loss.item() * data.size(0)
        # Backward pass: compute the gradients
        optimizer.zero_grad()
        loss.backward()
        # Optimization step: update the model parameters
        optimizer.step()
    if schedular is not None:
        schedular.step(running_loss)

    return running_loss

def test(model, test_loader, criterion, device = "cpu", do_output_confusion=False):

    model.eval()
    num_correct = 0
    num_samples = 0
    running_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()  # Count correct predictions
            num_samples += predictions.size(0)  # Count total samples
            running_loss += criterion(scores, y).item() * x.size(0)

            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    # Calculate accuracy
    print(f"\nGot {num_correct}/{num_samples} with:"
          f"\nAccuracy {(accuracy_score(all_labels, all_preds) * 100):.2f}%"
          f"\nBalanced Accuracy {(balanced_accuracy_score(all_labels, all_preds) * 100):.2f}%"
          f"\nF1-Score {f1_score(y_true=all_labels, y_pred=all_preds, average=None)}"
          )

    if do_output_confusion:
        cm = confusion_matrix(all_labels, all_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.show(block=False)

    # Set model back into training mode
    model.train()

    return (running_loss, all_preds, all_labels)

def plot_loss(train_losses, val_losses):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='red')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()

train_losses = []
val_losses = []
for epoch in range(max_epochs):
    print(f"Epoch [{epoch + 1}/{max_epochs}]")

    #train
    loss = train(model, train_loader, criterion, optimizer, scheduler, device)
    train_losses.append(loss / len(train_loader.dataset))

    #test/validate
    (loss, preds, labels) = test(model, val_loader, criterion, device)
    val_losses.append(loss / len(val_loader.dataset))

    if(early_stopper.early_stop(loss)):
        print(f"Stopping early at epoch [{epoch + 1}/{max_epochs}]")
        break

plot_loss(train_losses, val_losses)

# Test model on unseen inputs
test(model, test_loader, criterion, device, do_output_confusion=True)

# Ensure non-blocking graphics dont disappear
plt.show(block=True)

model.to('cpu')
torch.save(model.state_dict(), "model_weights/NAME_model.pth")