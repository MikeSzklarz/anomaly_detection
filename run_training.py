import argparse
import csv
import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

# --- Anomalib Imports ---
from anomalib.data import Folder
from anomalib.data.utils import ValSplitMode, read_image
from anomalib.deploy import ExportType, OpenVINOInferencer
from anomalib.engine import Engine
from anomalib.models import Padim, Patchcore
from anomalib.utils.visualization import ImageResult

# --- Scikit-learn Imports ---
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve

from lightning.pytorch import seed_everything

# Suppress minor warnings for a cleaner output
warnings.filterwarnings("ignore")


def run_experiment(args, directory: str, base_output_path: Path):
    """
    Runs a complete training, testing, and evaluation pipeline for a single directory.

    Args:
        args: Command-line arguments from argparse.
        directory (str): The name of the image directory to process.
        base_output_path (Path): The base path to save all results for this directory.
    """
    logging.info("-" * 50)
    logging.info(f"Starting Experiment for Directory: {directory}")
    logging.info(f"   Model: {args.model_name} | Backbone: {args.backbone} | Image Size: {args.image_size}")
    logging.info("-" * 50)

    # --- 1. Create Output Directories ---
    base_output_path.mkdir(parents=True, exist_ok=True)
    image_predictions_path = base_output_path / "image_predictions"
    if args.save_image_predictions:
        image_predictions_path.mkdir(exist_ok=True)

    # --- 2. Setup Datamodule (without image_size) ---
    root_dir = Path(args.base_data_dir, directory)
    datamodule = Folder(
        name=directory,
        root=root_dir,
        normal_dir="train/good",
        abnormal_dir="test/",
        val_split_mode=ValSplitMode.FROM_TEST,
        val_split_ratio=0.2,
        train_batch_size=8,
        eval_batch_size=8,
        seed=args.seed, # Ensure reproducibility with a fixed seed
    )
    datamodule.setup()

    # --- 3. Initialize Model (with pre_processor) ---
    model_class = {"Padim": Padim, "Patchcore": Patchcore}[args.model_name]
    
    # CORRECT WAY: Configure the pre-processor first
    pre_processor = model_class.configure_pre_processor(image_size=(args.image_size, args.image_size))

    # CORRECT WAY: Pass the pre_processor to the model during initialization
    model = model_class(
        pre_processor=pre_processor,
        backbone=args.backbone
    )

    # --- 4. Train Model ---
    engine = Engine(
        logger=False, # Disable lightning logger for cleaner console output
        max_epochs=10,
        devices=1,
    )
    logging.info("Starting training...")
    engine.fit(model=model, datamodule=datamodule)

    # --- 5. Test Model for Metrics ---
    logging.info("Training complete. Starting testing...")
    test_results = engine.test(
        model=model,
        datamodule=datamodule,
        ckpt_path=engine.trainer.checkpoint_callback.best_model_path,
    )

    # --- 6. Export for Inference ---
    logging.info("Exporting model to OpenVINO format...")
    export_path = base_output_path / "openvino"
    engine.export(
        model=model,
        export_type=ExportType.OPENVINO,
        export_root=export_path.parent,
    )
    openvino_model_path = base_output_path / "weights" / "openvino" / "model.bin"
    inferencer = OpenVINOInferencer(path=openvino_model_path, device="CPU")

    # --- 7. Run Inference and Collect Detailed Results ---
    logging.info("Running inference on all test images...")
    test_samples_df = datamodule.test_data.samples
    results_data = []

    for _, row in tqdm(test_samples_df.iterrows(), total=test_samples_df.shape[0], desc="Inferencing"):
        image_path = row["image_path"]
        try:
            image = read_image(path=image_path)
            result = inferencer.predict(image=image)
            pred = ImageResult.from_dataset_item(result.items[0])
            results_data.append({
                'image_path': image_path,
                'true_label': int(row["label_index"]),
                'pred_score': float(pred.pred_score),
                'anomaly_map': pred.anomaly_map,
            })
        except Exception as e:
            logging.warning(f"Skipping sample {image_path}. Error: {e}")

    results_df = pd.DataFrame(results_data)
    results_df['True Class'] = results_df['true_label'].map({0: "Normal", 1: "Abnormal"})

    # --- 8. Find Optimal Threshold and Generate Final Predictions ---
    fpr, tpr, thresholds = roc_curve(results_df['true_label'], results_df['pred_score'])
    optimal_idx = np.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    logging.info(f"Optimal threshold found: {optimal_threshold:.4f}")
    results_df['pred_label'] = (results_df['pred_score'] >= optimal_threshold).astype(int)
    results_df['Predicted Class'] = results_df['pred_label'].map({0: "Normal", 1: "Abnormal"})

    # --- 9. Generate and Save All Plots and Reports ---
    logging.info("Generating and saving plots and reports...")
    
    # Save the detailed results dataframe for local inspection
    detailed_results_to_save = results_df.drop(columns=['anomaly_map'])
    detailed_results_to_save.to_csv(base_output_path / "detailed_results.csv", index=False)

    # Classification Report
    report_dict = classification_report(
        results_df['true_label'],
        results_df['pred_label'],
        target_names=["Normal", "Abnormal"],
        output_dict=True,
    )
    # --- Capture the dataframe to be returned ---
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(base_output_path / "classification_report.csv")
    
    # ROC Curve
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:0.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.5)
    plt.savefig(base_output_path / "roc_curve.png")
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(results_df['true_label'], results_df['pred_label'])
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Predicted Normal", "Predicted Abnormal"],
                yticklabels=["True Normal", "True Abnormal"])
    plt.title("Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.savefig(base_output_path / "confusion_matrix.png")
    plt.close()

    # Score Distribution
    logging.info("Plotting score distribution histogram...")
    
    # --- New binning logic starts here ---
    num_bins = 100
    
    # Set a clean plot style
    sns.set_style("ticks")

    # Find the global min/max for all scores to create shared bins
    score_min = results_df['pred_score'].min()
    score_max = results_df['pred_score'].max()

    # Create a single set of bin edges for both plots
    # We use num_bins + 1 edges to create the desired number of bins
    bins_edges = np.linspace(score_min, score_max, num_bins + 1) 

    # Create a figure with 2 rows, 1 column of subplots.
    # sharex=True links the x-axes for easy comparison.
    fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Distribution of Anomaly Scores by True Class")

    # Check if scores are all identical to avoid plotting errors
    if results_df['pred_score'].nunique() == 1:
        kde_flag = False
        logging.warning("All anomaly scores are identical; KDE plot will be disabled.")
        # Create a manual bin range around the single value to ensure plotting works
        bins_edges = np.linspace(score_min - 0.5, score_max + 0.5, num_bins + 1) 
    else:
        kde_flag = True
    # --- New binning logic ends here ---

    # Plot 1: Normal Samples
    sns.histplot(
        data=results_df[results_df['True Class'] == 'Normal'],
        x='pred_score',
        kde=kde_flag,
        bins=bins_edges,  # Use shared bins
        color="blue",
        ax=axs[0]
    )
    axs[0].set_title("Normal Samples")
    axs[0].set_xlabel("") 
    sns.despine(ax=axs[0])

    # Plot 2: Abnormal Samples
    sns.histplot(
        data=results_df[results_df['True Class'] == 'Abnormal'],
        x='pred_score',
        kde=kde_flag,
        bins=bins_edges,  # Use shared bins
        color="red",
        ax=axs[1]
    )
    axs[1].set_title("Abnormal Samples")
    axs[1].set_xlabel("Anomaly Score")
    sns.despine(ax=axs[1])

    # Clean up layout and save the figure
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(base_output_path / "score_distribution.png")
    plt.close()

    # Save individual image predictions if flag is set
    if args.save_image_predictions:
        logging.info(f"Saving {len(results_df)} individual image predictions...")
        for _, row in tqdm(results_df.iterrows(), total=len(results_df), desc="Saving Images"):
            try:
                # --- This logic re-runs prediction to get all visualization components ---
                image_path = row["image_path"]
                
                # We must re-load the original image and re-run prediction to get the full result object
                image = read_image(path=image_path)
                result = inferencer.predict(image=image)
                pred_result = ImageResult.from_dataset_item(result.items[0])
                
                # --- Setup the 1x4 plot ---
                fig, axs = plt.subplots(1, 4, figsize=(20, 5))
                
                # Construct the title using data from our results dataframe
                fig.suptitle(
                    f"Image: {Path(image_path).name}\n" + 
                    f"TRUE: {row['True Class']} | PREDICTION: {row['Predicted Class']} (Score: {row['pred_score']:.4f})", 
                    fontsize=16
                )
                
                # Plot 1: Resized Image (what the model actually saw)
                axs[0].imshow(pred_result.image)
                axs[0].set_title("Resized Input Image")

                # Plot 2: Anomaly Map
                axs[1].imshow(pred_result.anomaly_map, cmap='viridis')
                axs[1].set_title("Anomaly Map")

                # Plot 3: Heat Map
                axs[2].imshow(pred_result.heat_map)
                axs[2].set_title("Heat Map")

                # Plot 4: Segmentation
                axs[3].imshow(pred_result.segmentations)
                axs[3].set_title("Segmentation")

                for ax in axs:
                    ax.axis('off')
                
                plt.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust layout for suptitle
                
                # Get the parent folder's name (e.g., 'chip', 'inclusion') and the original filename
                parent_folder_name = Path(image_path).parent.name
                image_stem = Path(image_path).stem

                # Combine them for a more descriptive filename like 'chip_007.png'
                save_name = f"{parent_folder_name}_{image_stem}.png"
                plt.savefig(image_predictions_path / save_name)
                plt.close(fig)
            
            except Exception as e:
                logging.warning(f"Could not generate plot for {Path(image_path).name}. Error: {e}")

    logging.info(f"Finished Experiment for Directory: {directory}")
    return test_results[0], report_df, detailed_results_to_save

def main():
    parser = argparse.ArgumentParser(description="Anomalib Training and Evaluation Script")
    parser.add_argument("--model_name", type=str, required=True, choices=["Padim", "Patchcore"], help="Model to use.")
    parser.add_argument("--backbone", type=str, required=True, help="Backbone for the model (e.g., resnet18, wide_resnet50_2).")
    parser.add_argument("--image_size", type=int, required=True, help="Image size for training and testing (e.g., 256).")
    parser.add_argument("--dirs_file", type=str, required=True, help="Path to a text file with directory names to process.")
    parser.add_argument("--base_data_dir", type=str, default="data/BowTie-New/original/", help="Base directory for the datasets.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save all experiment results.")
    parser.add_argument("--save_image_predictions", action="store_true", help="If set, save prediction plots for every test image.")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed for reproducibility.")
    args = parser.parse_args()

    # Set the global random seed for reproducibility
    seed_everything(args.seed, workers=True)

    # --- Setup main results directory and master CSV ---
    run_folder_name = f"{args.model_name}_{args.backbone}_{args.image_size}"
    main_output_dir = Path(args.results_dir) / run_folder_name
    main_output_dir.mkdir(parents=True, exist_ok=True)

    # --- Configure Logging ---
    log_file = main_output_dir / "run.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    master_csv_path = main_output_dir / "master_results.csv"
    master_report_path = main_output_dir / "master_classification_report.csv"
    master_detailed_path = main_output_dir / "master_detailed_results.csv"

    # Initialize master summary file
    master_csv_path.write_text("Directory,Model,Backbone,ImageSize,Image_F1Score,Image_AUROC\n")

    # Initialize master classification report file
    master_report_path.write_text("Directory,Class,precision,recall,f1-score,support\n")
    
    # Initialize master detailed results file
    master_detailed_path.write_text("Directory,image_path,true_label,pred_score,pred_label,True Class,Predicted Class\n")

    logging.info(f"Master files initialized in: {main_output_dir}")

    with open(args.dirs_file, 'r') as f:
        directories_to_process = [line.strip() for line in f if line.strip()]

    # --- UPDATE THE MAIN LOOP ---
    for directory in directories_to_process:
        dir_output_path = main_output_dir / directory
        try:
            # Capture the new return values
            summary_results, report_df, detailed_df = run_experiment(args, directory, dir_output_path)
            
            # --- 1. Append to master summary file (as before) ---
            with open(master_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                row = [
                    directory, args.model_name, args.backbone, args.image_size,
                    f"{summary_results.get('image_F1Score', 0):.4f}",
                    f"{summary_results.get('image_AUROC', 0):.4f}",
                ]
                writer.writerow(row)

            # --- 2. Append to master classification report ---
            report_df.reset_index(inplace=True)
            report_df.rename(columns={'index': 'Class'}, inplace=True)
            report_df['Directory'] = directory

            # --- FIX: Reorder columns to match the header ---
            report_df = report_df[['Directory', 'Class', 'precision', 'recall', 'f1-score', 'support']]
            report_df.to_csv(master_report_path, mode='a', header=False, index=False)

            # --- 3. Append to master detailed results ---
            detailed_df['Directory'] = directory

            # --- FIX: Reorder columns to match the header ---
            detailed_df = detailed_df[['Directory', 'image_path', 'true_label', 'pred_score', 'pred_label', 'True Class', 'Predicted Class']]
            detailed_df.to_csv(master_detailed_path, mode='a', header=False, index=False)

        except Exception as e:
            logging.error(f"CRITICAL ERROR running experiment for {directory}. Error: {e}", exc_info=True)
            with open(master_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                row = [directory, args.model_name, args.backbone, args.image_size, "ERROR", "ERROR"]
                writer.writerow(row)

    logging.info("All experiments complete!")
    logging.info(f"All results saved in: {main_output_dir}")

if __name__ == "__main__":
    main()