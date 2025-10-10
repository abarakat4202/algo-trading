import argparse
import os
import subprocess
from core import app
from fastapi import FastAPI
from typer import Typer

from scripts.train import Trainer

cli: Typer = app.make("typer")
web = FastAPI()

@cli.command()
def train(config: str = "config.yaml"):
  from scripts.train_fixed import Trainer
  trainer = Trainer()
  trainer.run_training()

@cli.command()
def train_fast(config: str = "config.yaml"):
  from scripts.train_optimized_fast import run_training_fast
  run_training_fast()

@cli.command()
def train_fast(config: str = "config.yaml"):
  from scripts.predict import run_prediction
  run_prediction()

@cli.command()
def predict(config: str = "config.yaml"):
  run(["python", "predict.py", "--config", config])


def run(cmd: list, cwd: str = "."):
    res = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)
    return res.stdout

# def serve(config: str = "config/example.yaml", host: str = "0.0.0.0", port: int = 8000):
#     run(["uvicorn", "chronos_trader.api:app", "--host", host, "--port", str(port)])

if __name__ == "__main__":
  cli()