import torch
from model import ChampionMLP  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ChampionMLP(num_classes=15).to(device)
model.load_state_dict(torch.load("champion_mlp.pt", map_location=device))
model.eval()

@torch.no_grad()
def predict(x):
    x = x.to(device)
    logits = model(x)
    return torch.argmax(logits, dim=1)