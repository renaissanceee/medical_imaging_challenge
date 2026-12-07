import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from dataset import (
    ISICDataset,
    build_transforms,
    read_metadata,
    split_metadata,
)

from model import SkinLesionClassifier, predict


def partial_auc(y_true, y_pred, min_tpr=0.80):
    """Competitiescore: partiële ROC AUC boven een TPR van 0.80."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    v_gt = np.abs(y_true - 1)   # draai de labels om
    v_pred = -y_pred            # draai voorspellingen om
    max_fpr = 1 - min_tpr
    scaled = roc_auc_score(v_gt, v_pred, max_fpr=max_fpr)
    return 0.5 * max_fpr**2 + (max_fpr - 0.5 * max_fpr**2) / (1.0 - 0.5) * (scaled - 0.5)


def run_training(args):
    """Build the training pipeline and save the best checkpoint."""
    # TODO:zet de seed voor reproduceerbaarheid + kies CPU
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    # lees de metadata in en splits per patient in train en validatieset 
    metadata = read_metadata(args.isic_2024_challenge_dir / "train-metadata.csv", training = True)
    
    # Quick mode: alle kwaadaardige letsels + een steekproef van 20.000 goedaardige.
    if args.quick:
        positives = metadata[metadata["target"] == 1]
        negatives = metadata[metadata["target"] == 0]
        negatives = negatives.sample(n=min(20000, len(negatives)), random_state=args.seed)
        metadata = pd.concat([positives, negatives]).reset_index(drop=True)
        print(f"Quick mode: {len(metadata)} afbeeldingen ({len(positives)} kwaadaardig)")
    train_meta, val_meta = split_metadata(metadata, seed=args.seed)
    image_path = args.isic_2024_challenge_dir / "train-image.hdf5"

    # maak de datasets en DataLoaders aan
    train_dataset = ISICDataset(train_meta, image_path, build_transforms(args.image_size, training=True), training=True)
    val_dataset = ISICDataset(val_meta, image_path, build_transforms(args.image_size, training=False), training=False)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # maak het model, de loss en de optimizer aan 
    model = SkinLesionClassifier().to(device)
    n_pos = int((train_meta["target"] == 1).sum())
    n_neg = int((train_meta["target"] == 0).sum())
    pos_weight = torch.tensor([(n_neg / n_pos) ** 0.5], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # train het model en bewaar telkens het beste model 
    val_targets = dict(zip(val_meta["isic_id"], val_meta["target"]))
    best_score = -1.0
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # trainen van het model
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["target"].to(device)

            optimizer.zero_grad()                # vorige gradients resetten
            logits = model(images)               # voorspellen
            loss = criterion(logits, targets)    # fout berekenen
            loss.backward()                      # gradienten berekenen
            optimizer.step()                     # gewichten aanpassen 

            total_loss += loss.item() * len(images)
        train_loss = total_loss / len(train_dataset)

        # valideren 
        ids, probs = predict(model, val_loader, device)
        y_true = [val_targets[i] for i in ids]
        score = partial_auc(y_true, probs)

        print (f"Epoch {epoch}/{args.epochs}, Train Loss: {train_loss:.4f}, Partial AUC: {score:.4f}")


        # beste model bewaren 
        if score > best_score:
            best_score = score
            torch.save(model.state_dict(), args.checkpoint)
            print(f"Best model saved in {args.checkpoint} with Partial AUC: {best_score:.4f}")

    print(f"Klaar. Beste validatiescore: {best_score:.4f}")



def run_prediction(args):
    """Load a checkpoint and export submission.csv."""

    # TODO: kies het toestel en laad het opgeslagen model
    device = torch.device("cpu")
    model = SkinLesionClassifier().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    # lees de testdata in en maak een dataloader 
    test_meta = read_metadata(args.isic_2024_challenge_dir / "test-metadata.csv", training=False)
    test_dataset = ISICDataset(test_meta, args.isic_2024_challenge_dir / "test-image.hdf5", build_transforms(args.image_size, training=False), training=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)


    # Voorspel en schrijf submission.csv weg 
    ids, probs = predict(model, test_loader, device)
    submission = pd.DataFrame({"isic_id": ids, "target": probs})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "submission.csv"
    submission.to_csv(output_path, index=False)
    print(f"{len(submission)} voorspellingen opgeslagen in {output_path}")
    


if __name__ == "__main__":

  parser = argparse.ArgumentParser(description="ISIC 2024 student lab")
  
  parser.add_argument("--quick", action="store_true", help="Snelle testmodus: gebruik maar een klein deel van de data")
  parser.add_argument("--mode", choices=("train", "predict"), default="train")
  parser.add_argument("--isic-2024-challenge-dir", type=Path, default=Path("isic-2024-challenge"))
  parser.add_argument("--checkpoint", type=Path, default=Path("outputs/model.pt"))
  parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
  parser.add_argument("--epochs", type=int, default=5)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--image-size", type=int, default=224)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-workers", type=int, default=0)
  args = parser.parse_args()

  if args.mode == "train":
      run_training(args)
  else:
      run_prediction(args)
