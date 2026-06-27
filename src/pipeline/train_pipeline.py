from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.logger import logger


def run_pipeline():
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE STARTED")
    logger.info("=" * 60)

    # Step 1 — Ingest
    print("\n[1/3] Data Ingestion...")
    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()
    print(f"      ✅ Train: {train_path} | Test: {test_path}")

    # Step 2 — Transform
    print("\n[2/3] Data Transformation...")
    transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = transformation.initiate_data_transformation(
        train_path, test_path
    )
    print(f"      ✅ Preprocessor saved: {preprocessor_path}")

    # Step 3 — Train
    print("\n[3/3] Model Training...")
    trainer = ModelTrainer()
    r2, best_model_name, report = trainer.initiate_model_trainer(train_arr, test_arr)

    logger.info("TRAINING PIPELINE COMPLETE")

    # Print leaderboard
    print("\n" + "=" * 55)
    print("  LEADERBOARD")
    print("=" * 55)
    for name, score in sorted(report.items(), key=lambda x: x[1], reverse=True):
        bar   = "█" * int(score * 30)
        medal = "🥇" if name == best_model_name else "  "
        print(f"  {medal} {name:<25} R²={score:.4f}  {bar}")
    print("=" * 55)
    print(f"  Best Model : {best_model_name}")
    print(f"  Final R²   : {r2:.4f}")
    print("=" * 55)
    print("\n✅ Training complete! Artifacts saved in artifacts/\n")

    return r2


if __name__ == "__main__":
    run_pipeline()
