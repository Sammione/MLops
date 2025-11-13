from pathlib import Path
from data_ingest import generate_synthetic_data
from preprocess import preprocess
from train import train_and_register
from evaluate import evaluate

def run_pipeline():
    raw = Path("data/raw/data.csv")
    processed_dir = Path("data/processed")
    models_dir = Path("models")
    generate_synthetic_data(raw, n=1000)
    preprocess(raw, processed_dir)
    result = train_and_register(processed_dir, models_dir)
    evaluate(Path(result["model_path"]), processed_dir)
    print("Pipeline finished successfully.")

if __name__ == "__main__":
    run_pipeline()