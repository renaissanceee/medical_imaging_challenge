import torch
from torch import nn
from torchgen import model


class SkinLesionClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
             # kleine CNN met 3 blokken bouwen. elke blok uit patronenzoeker + getallen stabiel houder + enkel positieve waarden achterlater + afbeeldingen half zo groot maker
             # aantal kanalen groeit per blok --> diper in het netwerk, meer verschillende patronen
        
        self.features = nn.Sequential(
            # maakt van elke afbeelding 64 getallen
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1), 
            nn.BatchNorm2d(16),  # normalizeren per batch
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # gemiddelde vaan elk kanaal
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), 
        )

        # TODO: Define a classification head with one output per image.
            # 1 linear laag zet 64 getallen om naar 1 getal per afbeelding (de logit)
        
        self.head = nn.Linear(in_features=64, out_features=1)

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
          # stuur de afbeeldingen door de convolutieblokken --> vorm [B, 64]
        x = self.features(images)
        
        # TODO: Apply the classification head.
            # de linear laag geeft per afbeelding 1 getal --> vorm [B, 1]
        logits = self.head(x)
        
        # TODO: Return logits with the required shape.
            # view(-1) maakt van [B, 1] een [B], dit werkt ook als B = 1
        
        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        return logits.view(-1)


def predict(model, loader, device):
    """Generate predictions.

    Returns:
    A tuple (isic_ids, probabilities) containing aligned lists.
    Each probability must be a finite number in [0, 1].
    """
    # TODO: Enable evaluation mode and disable gradient computation.
    # eval() zet het model in voorstelmodus; no_grad() bespaart geheugen (bij vorospellen leren we niets bij)
    model.eval()
    isic_ids = []
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)

  # TODO: Compute logits and convert them to probabilities.
        # sigmoid zet logits om naar kansen tussen 0 en 1 
            logits = model(images)
            probs = torch.sigmoid(logits)
  
  # TODO: Preserve the association between image IDs and predictions.
        # toevoegen van ID's en kansen telkens in dezelfde volgorde, dus isic_id[i] hoort altijd bij probabilities[i]
            isic_ids.extend(batch["isic_id"])
            probabilities.extend(probs.cpu().tolist())

    return isic_ids, probabilities


model = SkinLesionClassifier()
print(model)