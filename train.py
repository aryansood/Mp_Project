import os

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import transforms

from project3_skeleton.data import AMASSBatch
from project3_skeleton.data import LMDBDataset
from project3_skeleton.data_transforms import ExtractWindow
from project3_skeleton.data_transforms import ToTensor
from project3_skeleton.losses import jme
from project3_skeleton.motion_metrics import MetricsEngine


class CustomScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, d_model=128, warmup_steps=10000, last_epoch: int = -1):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)
    def get_lr(self):
        step = self.last_epoch+1
        scale = (self.d_model ** -0.5) * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        return [base_lr * scale for base_lr in self.base_lrs]



def validation(model, val_loader, metrics_engine ,start_seq_len = 0, seed_seq_len = 120, device = 'cuda'):
    model.eval()
    metrics_engine.reset()
    with torch.no_grad():
        for i, batch_data in enumerate(val_loader):
            batch_data = batch_data
            input_data = batch_data.poses[:, start_seq_len:seed_seq_len, :].to(device)
            target = batch_data.poses[:, seed_seq_len:, :]
            output =  model(input_data)[:, -24:, :]
            metrics_engine.compute_and_aggregate(output, target)
        tot_out = metrics_engine.get_final_metrics()
        return np.sum(tot_out['joint_angle'][:24])    
            
def run_model(input_tensor,model):
    return model(input_tensor)

def train(model,  
          device='cuda', 
          num_epochs=2000, 
          batch_size = 32, 
          num_workers = 4,
          start_seq_len = 0,
          seed_seq_len = 120, 
          target_seq_len = 24,
          random_seed = 42,
          learning_rate = 1.0,
          writer = None,
          val_cycle = 300,
          weight = 'weight/'):
    
    rng_extractor = np.random.RandomState(4313)
    window_size = seed_seq_len + target_seq_len
    train_transform = transforms.Compose([ExtractWindow(window_size, rng_extractor, mode='random'),
                                          ToTensor()])
    
    valid_transform = transforms.Compose([ToTensor()])

    train_data = LMDBDataset(os.path.join("data/", "training"), transform=train_transform,
                             filter_seq_len=window_size)
    valid_data = LMDBDataset(os.path.join("data/" "validation"), transform=valid_transform)

    train_loader = DataLoader(train_data,
                              batch_size=batch_size,
                              shuffle=True,
                              num_workers=num_workers,
                              collate_fn=AMASSBatch.from_sample_list)
    valid_loader = DataLoader(valid_data,
                              batch_size=batch_size,
                              shuffle=False,
                              num_workers=num_workers,
                              collate_fn=AMASSBatch.from_sample_list, drop_last=True)

    me = MetricsEngine([5, 10, 19, 24])
    me.reset()
    model.train()
    optimizer = Adam(model.parameters(), lr = 1.0)
    scheduler = CustomScheduler(optimizer)
    global_step = 0
    last_val = 100
    parity = 0
    for epoch in range(0, num_epochs):
        for i, batch_data in enumerate(train_loader):
            optimizer.zero_grad()
            batch_data = batch_data
            input_data = batch_data.poses[:, start_seq_len:seed_seq_len, :].to(device)
            target = batch_data.poses[:, seed_seq_len:, :].to(device)
            output = model(input_data)[:, -24:, :]
            loss = jme(output.view(output.shape[0], output.shape[1], 15, 9), target.view(target.shape[0], target.shape[1], 15, 9))
            loss.backward()
            optimizer.step()
            scheduler.step()
            writer.add_scalar("Loss/MSE", loss, epoch)
            print(loss.item())
            if global_step % val_cycle == 0:
                val_score = validation(model, valid_loader, me)
                writer.add_scalar("Score/Validation", val_score, epoch)
                print("Validation Eroor:", val_score)
                if val_score < last_val:
                    last_val = val_score
                    writer.add_scalar("Meta/Parity", parity, epoch)
                    if parity == 0:
                        torch.save(model.state_dict(), "weight/model_weight0.pth")
                        parity = 1
                    elif parity == 1:
                        torch.save(model.state_dict(), "weight/model_weight1.pth")
                        parity = 0
                model.train()

            writer.add_scalar("Meta/Epoch", epoch, epoch)
            global_step = global_step+1
            

