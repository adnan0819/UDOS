import yaml, argparse, torch, torch.nn as nn
from torch_geometric.loader import DataLoader

from data.dataset import BuildingGraphDataset
from models.gnn_refiner import GNNRefiner


def main(cfg):
    train_set = BuildingGraphDataset(cfg['data_root'], split="train", config=cfg)
    val_set = BuildingGraphDataset(cfg['data_root'], split="val", config=cfg)
    train_loader = DataLoader(train_set, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=1)
    model = GNNRefiner(node_dim=5, edge_dim=4,
                       hidden=cfg['model']['hidden_dim'],
                       num_layers=cfg['model']['num_gine_layers'],
                       use_aux=cfg['model']['use_aux_patch']).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['train']['lr'])
    loss_fn = nn.MSELoss()

    for epoch in range(cfg['train']['epochs']):
        model.train()
        for batch in train_loader:
            batch = batch.cuda()
            pred = model(batch)
            loss = loss_fn(pred, batch.y)     # y prepared in dataset
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"Epoch {epoch:03d} loss {loss.item():.4f}")

        # quick val
        model.eval()
        with torch.no_grad():
            vloss = 0
            for v in val_loader:
                v = v.cuda()
                vloss += loss_fn(model(v), v.y).item()
            print("val", vloss / len(val_loader))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg['data_root'] = args.data_root
    main(cfg)
