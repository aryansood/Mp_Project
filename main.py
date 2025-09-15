import torch
import os
from train import train
from evaluate import evaluate_test
from model.transformer_temporal_spatial import TransformerTemporalPos
from torch.utils.tensorboard import SummaryWriter
import sys

os.makedirs("weight/", exist_ok=True)
os.makedirs("best_weight/", exist_ok=True)
os.makedirs("prediction/", exist_ok=True)

if len(sys.argv) > 1 and sys.argv[1] == "--train":
    writer = SummaryWriter(log_dir="runs/machine_percpetion")
    models = TransformerTemporalPos()
    #Uncomment the line below if you want to use pre-trained weights.
    # models.load_state_dict(torch.load('best_weight/model_weight.pth'))
    models.to('cuda')
    train(models, writer=writer)

if len(sys.argv) > 1 and sys.argv[1] == "--test":
    models = TransformerTemporalPos()#.to('cuda')
    models.load_state_dict(torch.load('best_weight/model_weight.pth'))
    models.to('cuda')
    evaluate_test(models)

else:
    print(f"Usage: {sys.argv[0]} [--train|--test]")
    print("    --train trains the model starting from the best weights checkpoint")
    print("    --test runs the model evaluation on the best weights checkpoint to generate predictions_in{124}_out{24}.csv")
